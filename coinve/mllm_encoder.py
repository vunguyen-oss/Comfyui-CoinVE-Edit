"""Transformers-based Qwen3-VL-8B-Instruct encoder for CoinVE-Edit (Option A).

Features:
  - Exact CoinVE-Edit parity (system prompt, <|object_ref_start|> learnable query scatter,
    exact qwen_vl_utils sampling, exact processor grid derivation, MaskHead inference).
  - Zero vendored modeling_qwen3_vl.py fork: injects learnable_query via a scoped forward
    hook on the language model's embed_tokens layer (compatible with transformers 4.57+ and 5.x).
  - Merges the rank-256 MLLM LoRA directly into linear weights before optional FP8 weight-only
    storage (float8_e4m3fn + per-tensor scale), halving VRAM even on SM86 Ampere GPUs.
  - Clean on-demand GPU load / CPU offload so Wan2.1-14B gets full VRAM during sampling.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

import comfy.model_management

from .checkpoints import extract_mask_head_config, load_prefixed_tensors
from .mask_head import MaskHead
from .qwen_vl_utils import SPATIAL_MERGE_SIZE, process_pil_video_for_coinve
from .utils import QUERY_TOKEN, SYSTEM_PROMPT

logger = logging.getLogger("ComfyUI-CoinVE-Edit")

_FP8_E4M3_MAX = 448.0


class FP8WeightOnlyLinear(nn.Module):
    """Weight-only float8_e4m3fn Linear with per-tensor scale.

    De-quantizes on-the-fly to input dtype inside forward(), so it works on
    all CUDA architectures (including SM86 Ampere without hardware FP8 tensor cores)
    while cutting linear weight memory in half.
    """

    def __init__(self, linear: nn.Linear) -> None:
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        with torch.no_grad():
            w = linear.weight.detach().float()
            scale = (w.abs().max() / _FP8_E4M3_MAX).clamp(min=1e-12)
            w_fp8 = (w / scale).clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(torch.float8_e4m3fn)
            self.register_buffer("weight", w_fp8)
            self.register_buffer("weight_scale", scale.to(torch.float32))
            if linear.bias is not None:
                self.register_buffer("bias", linear.bias.detach().clone())
            else:
                self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight.to(dtype=x.dtype) * self.weight_scale.to(dtype=x.dtype)
        b = self.bias.to(dtype=x.dtype) if self.bias is not None else None
        return F.linear(x, w, b)


def _get_parent_and_attr(root: nn.Module, path: str) -> tuple[nn.Module, str]:
    parts = path.split(".")
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    return parent, parts[-1]


def _merge_mllm_lora_inplace(qwen_model: nn.Module, mllm_sd: dict[str, torch.Tensor]) -> int:
    """Merge CoinVE's rank-256 Qwen3-VL LoRA (alpha == rank -> scale 1.0) in-place."""
    prefix = "mllm.model."
    suffix_b = ".lora_B.default.weight"
    suffix_a = ".lora_A.default.weight"
    merged = 0
    with torch.no_grad():
        for key, weight_b in mllm_sd.items():
            if not key.startswith(prefix) or not key.endswith(suffix_b):
                continue
            key_a = key[: -len(suffix_b)] + suffix_a
            if key_a not in mllm_sd:
                continue
            mod_path = key[len(prefix) : -len(suffix_b)]
            try:
                parent, attr = _get_parent_and_attr(qwen_model, mod_path)
                linear = getattr(parent, attr)
            except AttributeError:
                # Fallback if a transformers revision drops one 'model.' level.
                alt_path = mod_path[len("model."):] if mod_path.startswith("model.") else f"model.{mod_path}"
                parent, attr = _get_parent_and_attr(qwen_model, alt_path)
                linear = getattr(parent, attr)

            if not isinstance(linear, nn.Linear):
                raise TypeError(f"Expected nn.Linear at {mod_path}, got {type(linear).__name__}")

            w_a = mllm_sd[key_a]
            # Merge in fp32 on the weight's current device (usually CPU at load time).
            delta = torch.mm(weight_b.float().to(linear.weight.device), w_a.float().to(linear.weight.device))
            linear.weight.copy_((linear.weight.float() + delta).to(linear.weight.dtype))
            merged += 1

    if merged == 0:
        raise RuntimeError(
            "Failed to match any MLLM LoRA weights in CoinVE checkpoint. "
            "Verify Qwen3-VL-8B-Instruct model path and transformers version."
        )
    return merged


def _quantize_language_layers_fp8(qwen_model: nn.Module) -> int:
    """Replace Qwen3-VL language_model transformer Linear layers with FP8WeightOnlyLinear."""
    targets: list[str] = []
    for name, mod in qwen_model.named_modules():
        if isinstance(mod, nn.Linear) and "language_model.layers." in name:
            targets.append(name)

    for name in targets:
        parent, attr = _get_parent_and_attr(qwen_model, name)
        old_lin = getattr(parent, attr)
        setattr(parent, attr, FP8WeightOnlyLinear(old_lin))
        del old_lin
    return len(targets)


def _load_qwen3_vl(
    model_path: str,
    compute_dtype: torch.dtype,
    attn_implementation: str,
) -> tuple[nn.Module, Any]:
    """Load Qwen3VLForConditionalGeneration and AutoProcessor across transformers 4.57+/5.x."""
    import transformers
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    # transformers 5.x prefers `dtype=`; 4.x uses `torch_dtype=`.
    major = int(transformers.__version__.split(".", 1)[0])
    dtype_kw = {"dtype": compute_dtype} if major >= 5 else {"torch_dtype": compute_dtype}

    load_kwargs: dict[str, Any] = {
        **dtype_kw,
        "low_cpu_mem_usage": True,
    }
    if attn_implementation and attn_implementation != "auto":
        load_kwargs["attn_implementation"] = attn_implementation

    model = Qwen3VLForConditionalGeneration.from_pretrained(model_path, **load_kwargs)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    processor = AutoProcessor.from_pretrained(model_path)
    return model, processor


def _build_connector(in_dim: int, out_dim: int, dtype: torch.dtype) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, out_dim, dtype=dtype),
        nn.GELU(approximate="tanh"),
        nn.Linear(out_dim, out_dim, dtype=dtype),
    )


class CoinVEMLLMBundle:
    """Self-contained Qwen3-VL-8B + CoinVE LoRA + Queries + Connector + MaskHead bundle."""

    def __init__(
        self,
        *,
        qwen_model: nn.Module,
        processor: Any,
        video_queries: torch.Tensor,
        image_queries: torch.Tensor,
        connector: nn.Sequential,
        mask_head: MaskHead,
        compute_dtype: torch.dtype,
        precision: str,
        cpu_offload: bool,
        model_path: str,
        checkpoint_path: str,
    ) -> None:
        self.model = qwen_model
        self.processor = processor
        self.video_queries = video_queries.to(dtype=compute_dtype).detach()
        self.image_queries = image_queries.to(dtype=compute_dtype).detach()
        self.connector = connector.to(dtype=compute_dtype).eval()
        self.mask_head = mask_head.to(dtype=compute_dtype).eval()
        self.compute_dtype = compute_dtype
        self.precision = precision
        self.cpu_offload = cpu_offload
        self.model_path = model_path
        self.checkpoint_path = checkpoint_path
        self._device = torch.device("cpu")

        self.query_token_id = self.processor.tokenizer.convert_tokens_to_ids(QUERY_TOKEN)
        self.video_pad_id = self.processor.tokenizer.convert_tokens_to_ids("<|video_pad|>")
        if self.query_token_id is None or self.query_token_id < 0:
            raise RuntimeError(f"Tokenizer missing {QUERY_TOKEN!r} token.")
        if self.video_pad_id is None or self.video_pad_id < 0:
            raise RuntimeError("Tokenizer missing '<|video_pad|>' token.")

        self.num_video_queries = int(self.video_queries.shape[0])
        self.num_image_queries = int(self.image_queries.shape[0])

    def to(self, device: torch.device | str) -> None:
        target = torch.device(device)
        if target == self._device:
            return
        self.model.to(target)
        self.connector.to(target)
        self.mask_head.to(target)
        self.video_queries = self.video_queries.to(target)
        self.image_queries = self.image_queries.to(target)
        self._device = target

    def offload_to_cpu(self) -> None:
        self.to("cpu")
        comfy.model_management.soft_empty_cache()

    def _build_messages(
        self,
        prompt: str,
        src_pil_full: list[Image.Image],
        max_pixels_per_frame: int,
    ) -> tuple[list[dict[str, Any]], int, torch.Tensor]:
        num_q = self.num_video_queries
        video_data: dict[str, Any] = {"type": "video", "video": src_pil_full}
        if max_pixels_per_frame > 0:
            video_data["max_pixels"] = max_pixels_per_frame
        messages = [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
            {
                "role": "user",
                "content": [
                    video_data,
                    {"type": "text", "text": prompt},
                    {"type": "text", "text": QUERY_TOKEN * num_q},
                ],
            },
        ]
        return messages, num_q, self.video_queries

    @torch.no_grad()
    def _forward_single(
        self,
        prompt: str,
        src_pil_full: list[Image.Image],
        max_pixels_per_frame: int,
        return_mask_features: bool,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor], Optional[tuple[int, int, int]]]:
        messages, num_q, learnable_query = self._build_messages(prompt, src_pil_full, max_pixels_per_frame)
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False
        )
        # Replicate CoinVE's exact qwen_vl_utils processing (no video_kwargs forwarded to processor).
        vid_tensor = process_pil_video_for_coinve(
            src_pil_full,
            max_pixels_per_frame=max_pixels_per_frame if max_pixels_per_frame > 0 else None,
        )
        inputs = self.processor(
            text=[text],
            images=None,
            videos=[vid_tensor],
            padding=True,
            return_tensors="pt",
        )
        inputs = inputs.to(self._device)
        for k, v in list(inputs.items()):
            if isinstance(v, torch.Tensor) and v.is_floating_point():
                inputs[k] = v.to(dtype=self.compute_dtype)

        input_ids = inputs["input_ids"]
        query_positions = input_ids[0] == self.query_token_id
        found_q = int(query_positions.sum().item())
        if found_q != num_q:
            raise RuntimeError(
                f"Expected {num_q} {QUERY_TOKEN!r} tokens in prompt, found {found_q}."
            )

        # Inject learnable query embeddings right after embed_tokens(input_ids) without
        # altering input_ids or forking modeling_qwen3_vl.py.
        embed_layer = self.model.get_input_embeddings()
        query_vec = learnable_query.to(device=self._device, dtype=self.compute_dtype)
        injected_count = {"calls": 0}

        def _inject_query_hook(_mod: nn.Module, _inp: tuple[Any, ...], output: torch.Tensor) -> torch.Tensor:
            if output.shape[1] == input_ids.shape[1] and injected_count["calls"] == 0:
                injected_count["calls"] += 1
                out = output.clone()
                out[:, query_positions, :] = query_vec.unsqueeze(0).to(dtype=out.dtype, device=out.device)
                return out
            return output

        hook_handle = embed_layer.register_forward_hook(_inject_query_hook)
        try:
            outputs = self.model(
                **inputs,
                output_attentions=False,
                output_hidden_states=True,
                return_dict=True,
                use_cache=False,
            )
        finally:
            hook_handle.remove()

        if injected_count["calls"] == 0:
            raise RuntimeError("Failed to inject CoinVE learnable_query embeddings via embed_tokens hook.")

        hidden_states = outputs.hidden_states[-1]
        query_hidden = hidden_states[:, query_positions, :]
        context = self.connector(query_hidden.to(dtype=self.compute_dtype))

        if not return_mask_features:
            return context.detach().cpu(), None, None

        video_pad_positions = input_ids[0] == self.video_pad_id
        visual_tokens = hidden_states[:, video_pad_positions, :].detach()
        t_pre, h_pre, w_pre = inputs["video_grid_thw"][0].tolist()
        t_v = int(t_pre)
        h_v = int(h_pre) // SPATIAL_MERGE_SIZE
        w_v = int(w_pre) // SPATIAL_MERGE_SIZE
        if t_v * h_v * w_v != visual_tokens.shape[1]:
            raise RuntimeError(
                f"Grid {(t_v, h_v, w_v)} product={t_v * h_v * w_v} != "
                f"visual_tokens={visual_tokens.shape[1]}"
            )
        return context.detach().cpu(), visual_tokens, (t_v, h_v, w_v)

    @torch.no_grad()
    def encode_compositional(
        self,
        *,
        prompts: list[str],
        global_prompt: str,
        src_pil_full: list[Image.Image],
        max_pixels_per_frame: int = 262144,
        unload_after: bool = True,
        skip_mask_head_indices: set[int] | None = None,
        progress_cb: Optional[Any] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, list[Optional[torch.Tensor]], Optional[tuple[int, int, int]]]:
        """Run 1 global + K per-instruction passes and predict masks where not overridden."""
        device = comfy.model_management.get_torch_device()
        skip_set = skip_mask_head_indices or set()
        total_steps = 1 + len(prompts)
        step = 0
        try:
            self.to(device)

            if progress_cb is not None:
                progress_cb(step, total_steps)
            global_ctx_cpu, _, _ = self._forward_single(
                prompt=global_prompt,
                src_pil_full=src_pil_full,
                max_pixels_per_frame=max_pixels_per_frame,
                return_mask_features=False,
            )
            step += 1

            local_contexts: list[torch.Tensor] = []
            mask_logits_list: list[Optional[torch.Tensor]] = []
            grids: list[tuple[int, int, int]] = []
            mh_dtype = next(self.mask_head.parameters()).dtype

            for idx, prompt in enumerate(prompts):
                if progress_cb is not None:
                    progress_cb(step, total_steps)
                need_mask = idx not in skip_set
                ctx_cpu, visual_tokens, grid = self._forward_single(
                    prompt=prompt,
                    src_pil_full=src_pil_full,
                    max_pixels_per_frame=max_pixels_per_frame,
                    return_mask_features=need_mask,
                )
                local_contexts.append(ctx_cpu)
                if need_mask:
                    assert visual_tokens is not None and grid is not None
                    t_v, h_v, w_v = grid
                    vis = visual_tokens.to(device=device, dtype=mh_dtype)
                    if self.mask_head.use_prompt_ctx:
                        ctx_dev = ctx_cpu.to(device=device, dtype=mh_dtype)
                        logits = self.mask_head(vis, t_v, h_v, w_v, ctx_features=ctx_dev)
                    else:
                        logits = self.mask_head(vis, t_v, h_v, w_v)
                    mask_logits_list.append(logits[0].detach().cpu())
                    grids.append(grid)
                else:
                    mask_logits_list.append(None)
                step += 1

            if progress_cb is not None:
                progress_cb(total_steps, total_steps)

            if grids and any(g != grids[0] for g in grids):
                raise RuntimeError(f"Per-instruction visual token grids differ: {grids}")

            local_contexts_t = torch.stack(local_contexts, dim=1)  # [1, K, L, 5120]
            return global_ctx_cpu, local_contexts_t, mask_logits_list, (grids[0] if grids else None)
        finally:
            if unload_after or self.cpu_offload:
                self.offload_to_cpu()


def load_coinve_mllm_bundle(
    *,
    qwen_model_path: str,
    checkpoint_path: str,
    precision: str = "fp8_e4m3fn",
    attn_implementation: str = "sdpa",
    cpu_offload: bool = True,
) -> CoinVEMLLMBundle:
    """Load Qwen3-VL-8B-Instruct + CoinVE MLLM LoRA + queries/connector + MaskHead."""
    qwen_model_path = qwen_model_path.strip()
    if not qwen_model_path:
        raise ValueError("qwen_model_path is required (local folder or 'Qwen/Qwen3-VL-8B-Instruct').")
    if os.path.isdir(qwen_model_path):
        qwen_model_path = str(Path(qwen_model_path).resolve())

    if precision == "bf16":
        compute_dtype = torch.bfloat16
        use_fp8 = False
    elif precision == "fp16":
        compute_dtype = torch.float16
        use_fp8 = False
    elif precision == "fp8_e4m3fn":
        compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        use_fp8 = True
    else:
        raise ValueError(f"Unsupported precision: {precision!r}")

    logger.info(
        "[CoinVE-Edit] Loading Qwen3-VL from %s (precision=%s, attn=%s)",
        qwen_model_path,
        precision,
        attn_implementation,
    )
    qwen_model, processor = _load_qwen3_vl(qwen_model_path, compute_dtype, attn_implementation)

    # Lazily read ONLY MLLM & MaskHead weights from the CoinVE safetensors file.
    mllm_sd = load_prefixed_tensors(
        checkpoint_path,
        ("mllm.", "mask_head.", "mask_predictor_config.", "mask_config."),
    )
    merged_count = _merge_mllm_lora_inplace(qwen_model, mllm_sd)
    logger.info("[CoinVE-Edit] Merged %d Qwen3-VL LoRA linear layers.", merged_count)

    if use_fp8:
        fp8_count = _quantize_language_layers_fp8(qwen_model)
        logger.info("[CoinVE-Edit] Quantized %d Qwen3-VL language layers to weight-only FP8.", fp8_count)

    video_queries = mllm_sd["mllm.video_queries.q"]
    image_queries = mllm_sd["mllm.image_queries.q"]
    conn_w0 = mllm_sd["mllm.connector.0.weight"]
    conn_w2 = mllm_sd["mllm.connector.2.weight"]
    in_dim = int(conn_w0.shape[1])
    out_dim = int(conn_w2.shape[0])

    connector = _build_connector(in_dim, out_dim, dtype=compute_dtype)
    connector.load_state_dict(
        {
            "0.weight": mllm_sd["mllm.connector.0.weight"],
            "0.bias": mllm_sd["mllm.connector.0.bias"],
            "2.weight": mllm_sd["mllm.connector.2.weight"],
            "2.bias": mllm_sd["mllm.connector.2.bias"],
        },
        strict=True,
    )

    mh_cfg = extract_mask_head_config(mllm_sd)
    vlm_dim = int(getattr(getattr(qwen_model.config, "text_config", qwen_model.config), "hidden_size"))
    mask_head = MaskHead(
        vlm_dim=vlm_dim,
        hidden=mh_cfg["hidden"],
        num_layers=mh_cfg["num_layers"],
        num_heads=mh_cfg["num_heads"],
        num_query=mh_cfg["num_query"],
        use_grid_pe=mh_cfg["use_grid_pe"],
        max_t_v=mh_cfg["max_t_v"],
        max_h_v=mh_cfg["max_h_v"],
        max_w_v=mh_cfg["max_w_v"],
        use_prompt_ctx=mh_cfg["use_prompt_ctx"],
        ctx_dim=mh_cfg["ctx_dim"],
    )
    mh_sd = {k[len("mask_head."):]: v for k, v in mllm_sd.items() if k.startswith("mask_head.")}
    if not mh_sd:
        raise RuntimeError("CoinVE checkpoint is missing 'mask_head.*' weights.")
    mask_head.load_state_dict(mh_sd, strict=True)
    for p in mask_head.parameters():
        p.requires_grad_(False)
    for p in connector.parameters():
        p.requires_grad_(False)

    return CoinVEMLLMBundle(
        qwen_model=qwen_model,
        processor=processor,
        video_queries=video_queries,
        image_queries=image_queries,
        connector=connector,
        mask_head=mask_head,
        compute_dtype=compute_dtype,
        precision=precision,
        cpu_offload=cpu_offload,
        model_path=qwen_model_path,
        checkpoint_path=checkpoint_path,
    )
