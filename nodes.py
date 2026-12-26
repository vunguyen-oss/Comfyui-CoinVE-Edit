"""Pure ComfyUI V3 custom nodes for CoinVE-Edit compositional video editing."""
from __future__ import annotations

import logging
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from typing_extensions import override

import comfy.model_management
import comfy.model_sampling
import comfy.patcher_extension
import comfy.weight_adapter
from comfy.ldm.wan.model import VaceWanModel
from comfy_api.latest import ComfyAPISync, ComfyExtension, io

from .coinve.checkpoints import (
    extract_dit_lora_pairs,
    extract_residual_alphas,
    list_coinve_checkpoints,
    load_prefixed_tensors,
    resolve_coinve_checkpoint,
)
from .coinve.mask_head import postprocess_mask, process_mask_entries_to_grid
from .coinve.mllm_encoder import CoinVEMLLMBundle, load_coinve_mllm_bundle
from .coinve.residual_attn import make_coinve_diffusion_wrapper
from .coinve.utils import (
    MASK_COLORS,
    build_global_prompt,
    crop_and_resize_pil,
    images_tensor_to_resized_pil,
    normalize_user_mask,
    parse_prompts_list,
    render_masks_overlay,
    upsample_masks_to_video,
)

logger = logging.getLogger("ComfyUI-CoinVE-Edit")

CoinVEMLLMType = io.Custom("COINVE_MLLM")
CoinVEDataType = io.Custom("COINVE_DATA")
CoinVERegionsType = io.Custom("COINVE_REGIONS")


class CoinVEQwenVLLoader(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="CoinVEQwenVLLoader",
            display_name="CoinVE Qwen3-VL Loader",
            category="video/CoinVE-Edit",
            description=(
                "Loads Qwen3-VL-8B-Instruct and merges CoinVE-Edit's rank-256 MLLM LoRA, "
                "learnable video queries, connector, and MaskHead from the CoinVE checkpoint. "
                "Supports BF16/FP16 and weight-only FP8 (works on Ampere/Ada/Hopper/Blackwell)."
            ),
            inputs=[
                io.String.Input(
                    "qwen_model_path",
                    default="Qwen/Qwen3-VL-8B-Instruct",
                    tooltip="Local directory containing Qwen3-VL-8B-Instruct or HuggingFace repo ID.",
                ),
                io.Combo.Input(
                    "checkpoint_name",
                    options=list_coinve_checkpoints(),
                    tooltip="coinve_edit_composite_vllm256_dit128.safetensors inside models/coinve or models/loras.",
                ),
                io.Combo.Input(
                    "precision",
                    options=["fp8_e4m3fn", "bf16", "fp16"],
                    default="fp8_e4m3fn",
                    tooltip="fp8_e4m3fn stores language-model linears in weight-only FP8 (~50% lower VRAM).",
                ),
                io.Combo.Input(
                    "attn_implementation",
                    options=["sdpa", "auto", "eager", "flash_attention_2"],
                    default="sdpa",
                ),
                io.Boolean.Input(
                    "cpu_offload",
                    default=True,
                    tooltip="Keep Qwen3-VL on CPU when idle so Wan2.1-14B gets full GPU VRAM.",
                ),
                io.String.Input(
                    "custom_checkpoint_path",
                    default="",
                    optional=True,
                    tooltip="Optional absolute path overriding checkpoint_name.",
                ),
            ],
            outputs=[
                CoinVEMLLMType.Output(id="coinve_mllm", display_name="coinve_mllm"),
            ],
        )

    @classmethod
    def execute(
        cls,
        qwen_model_path: str,
        checkpoint_name: str,
        precision: str,
        attn_implementation: str,
        cpu_offload: bool,
        custom_checkpoint_path: str = "",
    ) -> io.NodeOutput:
        ckpt_path = resolve_coinve_checkpoint(checkpoint_name, custom_checkpoint_path)
        bundle = load_coinve_mllm_bundle(
            qwen_model_path=qwen_model_path,
            checkpoint_path=ckpt_path,
            precision=precision,
            attn_implementation=attn_implementation,
            cpu_offload=cpu_offload,
        )
        return io.NodeOutput(bundle)


class CoinVEEditRegions(io.ComfyNode):
    MAX_REGIONS = 5

    @classmethod
    def define_schema(cls) -> io.Schema:
        inputs: list[io.Input] = []
        for i in range(1, cls.MAX_REGIONS + 1):
            inputs.append(
                io.Mask.Input(
                    f"mask_{i}",
                    optional=True,
                    tooltip=(
                        f"Optional user mask ([H, W] or [T, H, W]) for region {i}. "
                        "Skips MaskHead and sigmoid so exact [0, 1] values stay intact."
                    ),
                )
            )
        for i in range(1, cls.MAX_REGIONS + 1):
            inputs.append(
                io.String.Input(
                    f"prompt_{i}",
                    default="",
                    multiline=False,
                    tooltip=f"Editing instruction for region {i}. Leave blank to ignore this slot.",
                )
            )
        return io.Schema(
            node_id="CoinVEEditRegions",
            display_name="CoinVE Edit Regions",
            category="video/CoinVE-Edit",
            description=(
                "Define up to 5 editing instructions with their own user-defined masks in one node "
                "(matches CoinVE-Edit's 2-5 instruction range). Blank prompt slots are skipped."
            ),
            inputs=inputs,
            outputs=[
                CoinVERegionsType.Output(id="regions", display_name="regions"),
            ],
        )

    @classmethod
    def execute(
        cls,
        mask_1: torch.Tensor | None = None,
        mask_2: torch.Tensor | None = None,
        mask_3: torch.Tensor | None = None,
        mask_4: torch.Tensor | None = None,
        mask_5: torch.Tensor | None = None,
        prompt_1: str = "",
        prompt_2: str = "",
        prompt_3: str = "",
        prompt_4: str = "",
        prompt_5: str = "",
    ) -> io.NodeOutput:
        pairs = [
            (prompt_1, mask_1),
            (prompt_2, mask_2),
            (prompt_3, mask_3),
            (prompt_4, mask_4),
            (prompt_5, mask_5),
        ]
        regions: list[dict[str, Any]] = []
        for idx, (prompt, mask) in enumerate(pairs, start=1):
            cleaned = (prompt or "").strip()
            if not cleaned:
                continue
            regions.append({"prompt": cleaned, "mask": mask})
        if not regions:
            raise ValueError("CoinVE Edit Regions requires at least one non-empty prompt (prompt_1..prompt_5).")
        return io.NodeOutput(regions)


class CoinVEEncode(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="CoinVEEncode",
            display_name="CoinVE Encode Video & Instructions",
            category="video/CoinVE-Edit",
            description=(
                "Quantizes source video frames to 4k+1 (divisible by 32), encodes the global prompt "
                "and each individual instruction with Qwen3-VL + MaskHead, encodes source frames via "
                "Wan VAE, and optionally unloads Qwen3-VL before sampling."
            ),
            inputs=[
                CoinVEMLLMType.Input("coinve_mllm"),
                io.Vae.Input("vae", tooltip="Wan2.1 VAE."),
                io.Image.Input("image", tooltip="Source video frames [T, H, W, 3]."),
                io.String.Input(
                    "prompts_text",
                    multiline=True,
                    default="",
                    tooltip="One editing instruction per line (typically 2-5 instructions).",
                ),
                io.Int.Input(
                    "max_pixels",
                    default=921600,
                    min=65536,
                    max=2073600,
                    step=1024,
                    tooltip="Max pixels per frame for source video resize (921600 ~= 720p).",
                ),
                io.Int.Input(
                    "max_frames",
                    default=49,
                    min=5,
                    max=100001,
                    step=4,
                    tooltip="Maximum frames read from image (quantized down to 4k+1).",
                ),
                io.Int.Input(
                    "mllm_max_pixels_per_frame",
                    default=262144,
                    min=65536,
                    max=1048576,
                    step=1024,
                    tooltip="Per-frame pixel cap passed to Qwen3-VL (training default: 262144).",
                ),
                io.Combo.Input(
                    "global_prompt_format",
                    options=["concat", "numbered"],
                    default="concat",
                ),
                io.String.Input(
                    "global_prompt_separator",
                    default=", ",
                ),
                io.String.Input(
                    "global_prompt_prefix",
                    default="",
                    optional=True,
                ),
                io.Combo.Input(
                    "mask_source",
                    options=["prefer_user", "user_only", "predicted_only"],
                    default="prefer_user",
                    tooltip=(
                        "prefer_user: use connected mask (skipping MaskHead), otherwise predict. "
                        "user_only: require the mask input to be connected. "
                        "predicted_only: always use CoinVE's MaskHead."
                    ),
                ),
                io.Boolean.Input(
                    "unload_mllm_after",
                    default=True,
                    tooltip="Move Qwen3-VL + MaskHead back to CPU and free VRAM before Wan2.1 sampling.",
                ),
                io.Mask.Input(
                    "mask",
                    optional=True,
                    tooltip=(
                        "Optional single user mask ([H, W] or [T, H, W]) applied to all instructions "
                        "when regions is not connected (skips MaskHead and sigmoid)."
                    ),
                ),
                CoinVERegionsType.Input(
                    "regions",
                    optional=True,
                    tooltip=(
                        "Optional CoinVE Edit Regions node (up to 5 prompt + user mask pairs). "
                        "Overrides prompts_text and mask when connected."
                    ),
                ),
            ],
            outputs=[
                io.Conditioning.Output(id="positive", display_name="positive"),
                io.Conditioning.Output(id="negative", display_name="negative"),
                CoinVEDataType.Output(id="coinve_data", display_name="coinve_data"),
                io.Latent.Output(id="empty_latent", display_name="empty_latent"),
                io.Image.Output(id="image", display_name="image"),
                io.Image.Output(id="mask_overlay", display_name="mask_overlay"),
                io.Mask.Output(id="mask", display_name="mask"),
            ],
        )

    @classmethod
    def execute(
        cls,
        coinve_mllm: CoinVEMLLMBundle,
        vae: Any,
        image: torch.Tensor,
        prompts_text: str,
        max_pixels: int,
        max_frames: int,
        mllm_max_pixels_per_frame: int,
        global_prompt_format: str,
        global_prompt_separator: str,
        mask_source: str,
        unload_mllm_after: bool,
        global_prompt_prefix: str = "",
        mask: torch.Tensor | None = None,
        regions: list[dict[str, Any]] | None = None,
    ) -> io.NodeOutput:
        if regions:
            prompts = [str(r["prompt"]).strip() for r in regions if str(r.get("prompt", "")).strip()]
            if not prompts:
                raise ValueError("Connected regions contain no non-empty prompts.")
            region_masks: list[torch.Tensor | None] = [
                r.get("mask") for r in regions if str(r.get("prompt", "")).strip()
            ]
        else:
            prompts = parse_prompts_list(prompts_text)
            if not prompts:
                raise ValueError(
                    "Provide at least one editing instruction in prompts_text (one per line) or connect regions."
                )
            region_masks = [mask] * len(prompts)

        pil_frames, resized_tensor = images_tensor_to_resized_pil(
            image,
            max_frames=max_frames,
            max_pixels=max_pixels,
            div_factor=32,
        )
        t_dit, h, w, _ = resized_tensor.shape
        global_prompt = build_global_prompt(
            prompts,
            fmt=global_prompt_format,
            separator=global_prompt_separator,
            prefix=global_prompt_prefix or "",
        )

        # Resolve per-instruction user masks before running Qwen3-VL so MaskHead is skipped when overridden.
        effective_user_masks: dict[int, torch.Tensor] = {}
        if mask_source != "predicted_only":
            for i, rm in enumerate(region_masks):
                if rm is not None:
                    effective_user_masks[i] = rm
        if mask_source == "user_only":
            missing = [i for i in range(len(prompts)) if i not in effective_user_masks]
            if missing:
                raise ValueError(
                    f"mask_source='user_only' requires a mask for every instruction, "
                    f"but missing on indices: {missing}"
                )
        skip_mask_head_indices = set(effective_user_masks.keys())

        # Free currently loaded ComfyUI models before bringing Qwen3-VL onto GPU.
        comfy.model_management.unload_all_models()
        comfy.model_management.soft_empty_cache()

        def _progress(cur: int, total: int) -> None:
            try:
                ComfyAPISync.execution.set_progress(float(cur), float(max(total, 1)))
            except Exception:
                pass

        global_ctx, local_contexts, mask_logits_list, grid_thw = coinve_mllm.encode_compositional(
            prompts=prompts,
            global_prompt=global_prompt,
            src_pil_full=pil_frames,
            max_pixels_per_frame=mllm_max_pixels_per_frame,
            unload_after=unload_mllm_after,
            skip_mask_head_indices=skip_mask_head_indices,
            progress_cb=_progress,
        )

        mask_entries: list[dict[str, Any]] = []
        norm_cache: dict[int, torch.Tensor] = {}
        for i in range(len(prompts)):
            if i in effective_user_masks:
                src_m = effective_user_masks[i]
                obj_id = id(src_m)
                if obj_id not in norm_cache:
                    norm_cache[obj_id] = normalize_user_mask(src_m, t_dit, h, w)
                mask_entries.append({"data": norm_cache[obj_id], "is_probs": True})
            else:
                pred = mask_logits_list[i]
                if pred is None:
                    raise RuntimeError(f"Missing predicted mask for instruction {i}.")
                mask_entries.append({"data": pred, "is_probs": False})

        # Encode resized source video with Wan2.1 VAE (ComfyUI stores raw unnormalized latents).
        src_latent_raw = vae.encode(resized_tensor).detach().cpu()
        t_lat = ((t_dit - 1) // 4) + 1
        empty_latent = {
            "samples": torch.zeros(
                (1, 16, t_lat, h // 8, w // 8),
                device=comfy.model_management.intermediate_device(),
            )
        }

        masks_video = process_mask_entries_to_grid(mask_entries, (t_dit, h, w), mode="sigmoid")
        mask_overlay = render_masks_overlay(resized_tensor, masks_video, alpha=0.55)
        out_mask = masks_video.max(dim=0).values.clamp(0.0, 1.0)

        positive = [[global_ctx, {}]]
        negative = [[torch.zeros_like(global_ctx), {}]]
        coinve_data = {
            "prompts": prompts,
            "global_prompt": global_prompt,
            "local_contexts": local_contexts,
            "mask_entries": mask_entries,
            "source_latent": src_latent_raw,
            "grid_thw": grid_thw,
            "num_frames": t_dit,
            "height": h,
            "width": w,
        }

        user_count = len(effective_user_masks)
        logger.info(
            "[CoinVE-Edit] Encoded K=%d instructions (user_masks=%d, predicted=%d), frames=%d (%dx%d), mask_mean=%.3f",
            len(prompts),
            user_count,
            len(prompts) - user_count,
            t_dit,
            w,
            h,
            float(out_mask.mean().item()),
        )
        return io.NodeOutput(
            positive,
            negative,
            coinve_data,
            empty_latent,
            resized_tensor,
            mask_overlay,
            out_mask,
        )


class CoinVEApplyModel(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="CoinVEApplyModel",
            display_name="CoinVE Apply Adapter & Residual Attention",
            category="video/CoinVE-Edit",
            description=(
                "Applies CoinVE-Edit's rank-128 DiT LoRA (remapping .orig keys), vae_condition "
                "source residual, text_embedding bypass, and region-aware residual cross-attention "
                "to a ComfyUI Wan2.1-T2V-14B MODEL (supports BF16 and FP8)."
            ),
            inputs=[
                io.Model.Input("model", tooltip="Wan2.1-T2V-14B MODEL (BF16 or FP8)."),
                io.Combo.Input(
                    "checkpoint_name",
                    options=list_coinve_checkpoints(),
                    tooltip="coinve_edit_composite_vllm256_dit128.safetensors inside models/coinve or models/loras.",
                ),
                CoinVEDataType.Input("coinve_data"),
                io.Float.Input("dit_lora_strength", default=1.0, min=-2.0, max=2.0, step=0.05),
                io.Float.Input(
                    "residual_alpha_scale",
                    default=1.0,
                    min=0.0,
                    max=5.0,
                    step=0.05,
                    tooltip="Multiplier on each block's residual_alpha from the checkpoint.",
                ),
                io.Float.Input(
                    "residual_alpha_override",
                    default=-1.0,
                    min=-1.0,
                    max=2.0,
                    step=0.05,
                    tooltip="Set >= 0 to override all 40 layers' residual_alpha (official default: 0.1).",
                ),
                io.Combo.Input(
                    "residual_mode",
                    options=["replace_delta", "additive"],
                    default="replace_delta",
                ),
                io.Combo.Input(
                    "mask_postprocess",
                    options=["sigmoid", "binary", "none"],
                    default="sigmoid",
                ),
                io.Float.Input("mask_threshold", default=0.5, min=0.0, max=1.0, step=0.01),
                io.Float.Input("mask_floor", default=0.0, min=0.0, max=1.0, step=0.01),
                io.Int.Input("mask_dilate_px", default=0, min=0, max=16, step=1),
                io.Combo.Input(
                    "interpolate_mode",
                    options=["trilinear", "nearest"],
                    default="trilinear",
                ),
                io.Float.Input("source_cond_strength", default=1.0, min=0.0, max=2.0, step=0.05),
                io.Float.Input(
                    "sigma_shift",
                    default=5.0,
                    min=0.0,
                    max=100.0,
                    step=0.1,
                    tooltip="FlowMatch sigma shift (official default: 5.0). Set 0 to keep model's existing shift.",
                ),
                io.String.Input(
                    "custom_checkpoint_path",
                    default="",
                    optional=True,
                    tooltip="Optional absolute path overriding checkpoint_name.",
                ),
                io.Mask.Input(
                    "mask",
                    optional=True,
                    tooltip=(
                        "Optional user mask override ([H, W] or [T, H, W]) applied without re-running "
                        "Qwen3-VL. Skips sigmoid so exact [0, 1] values stay intact."
                    ),
                ),
                io.Float.Input(
                    "source_cond_in_mask_scale",
                    default=1.0,
                    min=0.0,
                    max=1.0,
                    step=0.05,
                    optional=True,
                    tooltip=(
                        "Multiplier on CoinVE's vae_condition * sigma residual INSIDE the mask union "
                        "(1.0 = exact upstream parity; 0.0-0.4 suppresses the masked subject's silhouette "
                        "for cleaner removals while keeping unmasked areas locked at 1.0)."
                    ),
                ),
            ],
            outputs=[
                io.Model.Output(id="model", display_name="model"),
            ],
        )

    @classmethod
    def execute(
        cls,
        model: Any,
        checkpoint_name: str,
        coinve_data: dict[str, Any],
        dit_lora_strength: float,
        residual_alpha_scale: float,
        residual_alpha_override: float,
        residual_mode: str,
        mask_postprocess: str,
        mask_threshold: float,
        mask_floor: float,
        mask_dilate_px: int,
        interpolate_mode: str,
        source_cond_strength: float,
        sigma_shift: float,
        custom_checkpoint_path: str = "",
        mask: torch.Tensor | None = None,
        source_cond_in_mask_scale: float = 1.0,
    ) -> io.NodeOutput:
        ckpt_path = resolve_coinve_checkpoint(checkpoint_name, custom_checkpoint_path)
        dit_sd = load_prefixed_tensors(
            ckpt_path,
            ("dit.", "vae_condition.", "residual_attention_module.", "residual_attention_config."),
        )

        patched = model.clone()

        # 1. Apply DiT rank-128 LoRA via ComfyUI's native ModelPatcher + LoRAAdapter
        #    (handles BF16 and FP8 quantized weights cleanly).
        if dit_lora_strength != 0.0:
            pairs = extract_dit_lora_pairs(dit_sd)
            model_keys = set(patched.model_state_dict().keys())
            patch_dict: dict[str, Any] = {}
            missing = 0
            for comfy_key, (mat_up, mat_down) in pairs.items():
                if comfy_key not in model_keys:
                    missing += 1
                    continue
                rank = float(mat_down.shape[0])
                # CoinVE trained with lora_alpha == lora_rank (scale = 1.0).
                adapter = comfy.weight_adapter.LoRAAdapter(
                    set(),
                    (mat_up, mat_down, rank, None, None, None),
                )
                patch_dict[comfy_key] = adapter
            if not patch_dict:
                raise RuntimeError(
                    "No CoinVE DiT LoRA keys matched the provided MODEL. "
                    "Ensure you loaded Wan2.1-T2V-14B (not I2V/1.3B/Wan2.2)."
                )
            patched.add_patches(patch_dict, strength_patch=dit_lora_strength)
            logger.info(
                "[CoinVE-Edit] Added %d DiT LoRA patches (missing=%d, strength=%.2f).",
                len(patch_dict),
                missing,
                dit_lora_strength,
            )

        # 2. Extract vae_condition and per-block residual_alpha.
        if "vae_condition.patch_embedding.weight" not in dit_sd:
            raise RuntimeError("CoinVE checkpoint is missing 'vae_condition.patch_embedding.weight'.")
        vae_cond_w = dit_sd["vae_condition.patch_embedding.weight"]
        vae_cond_b = dit_sd.get("vae_condition.patch_embedding.bias", None)

        num_blocks = len(patched.model.diffusion_model.blocks)
        if residual_alpha_override >= 0.0:
            layer_alphas = [float(residual_alpha_override)] * num_blocks
        else:
            ckpt_alphas = extract_residual_alphas(dit_sd)
            if len(ckpt_alphas) == num_blocks:
                layer_alphas = ckpt_alphas
            else:
                default_a = float(
                    dit_sd["residual_attention_config.alpha_init"].item()
                    if "residual_attention_config.alpha_init" in dit_sd
                    else 0.1
                )
                logger.warning(
                    "[CoinVE-Edit] Checkpoint has %d residual_alphas for %d blocks; using %.3f.",
                    len(ckpt_alphas),
                    num_blocks,
                    default_a,
                )
                layer_alphas = [default_a] * num_blocks

        # 3. Apply FlowMatch sigma shift=5.0 unless user sets 0 to manage it externally.
        if sigma_shift > 0.0:
            class _CoinVEModelSampling(
                comfy.model_sampling.ModelSamplingDiscreteFlow,
                comfy.model_sampling.CONST,
            ):
                pass

            original = patched.get_model_object("model_sampling")
            ms = _CoinVEModelSampling(patched.model.model_config)
            ms.set_parameters(shift=sigma_shift, multiplier=1000)
            if hasattr(original, "noise_scale"):
                ms.set_noise_scale(original.noise_scale)
            patched.add_object_patch("model_sampling", ms)

        # 4. Resolve mask entries (allow optional override_masks without re-running Qwen3-VL).
        base_entries = coinve_data.get("mask_entries")
        if base_entries is None:
            logits = coinve_data["mask_logits"]
            base_entries = [{"data": logits[i], "is_probs": False} for i in range(logits.shape[0])]
        else:
            base_entries = [dict(e) for e in base_entries]

        if mask is not None:
            t_dit = int(coinve_data["num_frames"])
            h_vid = int(coinve_data["height"])
            w_vid = int(coinve_data["width"])
            norm_m = normalize_user_mask(mask, t_dit, h_vid, w_vid)
            base_entries = [{"data": norm_m, "is_probs": True} for _ in range(len(base_entries))]

        # 5. Register WrappersMP.DIFFUSION_MODEL wrapper (bypass text_embedding, inject
        #    vae_condition * sigma, run residual composite cross-attention).
        wrapper_kwargs = {
            "vae_cond_weight": vae_cond_w,
            "vae_cond_bias": vae_cond_b,
            "source_latent_raw": coinve_data["source_latent"],
            "process_latent_in": patched.model.process_latent_in,
            "local_contexts": coinve_data["local_contexts"],
            "mask_entries": base_entries,
            "layer_alphas": layer_alphas,
            "alpha_scale": residual_alpha_scale,
            "residual_mode": residual_mode,
            "mask_postprocess_mode": mask_postprocess,
            "mask_threshold": mask_threshold,
            "mask_floor": mask_floor,
            "mask_dilate_px": mask_dilate_px,
            "interpolate_mode": interpolate_mode,
            "source_cond_strength": source_cond_strength,
            "source_cond_in_mask_scale": source_cond_in_mask_scale,
        }
        wrapper = make_coinve_diffusion_wrapper(**wrapper_kwargs)
        patched.set_attachments("coinve_wrapper_kwargs", wrapper_kwargs)
        patched.remove_wrappers_with_key(
            comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL,
            "coinve_edit",
        )
        patched.add_wrapper_with_key(
            comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL,
            "coinve_edit",
            wrapper,
        )
        return io.NodeOutput(patched)


class CoinVEApplyVACE(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="CoinVEApplyVACE",
            display_name="CoinVE Apply VACE Reference (Experimental)",
            category="video/CoinVE-Edit",
            is_experimental=True,
            description=(
                "Opt-in reference-image guidance for CoinVE-Edit using a Wan2.1-VACE-module-14B "
                "loaded via KJNodes DiffusionModelLoaderKJ. Chain AFTER CoinVEApplyModel. "
                "Prepends 1..N reference images as clean VACE slots with a neutral video body "
                "so CoinVE keeps full control of source-video motion and masks. "
                "Wire latent -> KSampler, then TrimVideoLatent(trim_amount=trim_latent) -> VAEDecode."
            ),
            inputs=[
                io.Model.Input(
                    "model",
                    tooltip="VaceWanModel loaded with Wan2_1-VACE-module-14B and already passed through CoinVEApplyModel.",
                ),
                io.Vae.Input("vae", tooltip="Wan2.1 VAE."),
                CoinVEDataType.Input("coinve_data"),
                io.Image.Input(
                    "reference_images",
                    tooltip="One or more reference images [N, H, W, 3]. Each image becomes a prepended VACE ref frame.",
                ),
                io.Float.Input(
                    "vace_strength",
                    default=0.3,
                    min=0.0,
                    max=2.0,
                    step=0.05,
                    tooltip="Additive strength of VACE residual blocks (recommended starting range: 0.1-0.4).",
                ),
                io.Combo.Input(
                    "ref_fit_mode",
                    options=["pad_white", "center_crop"],
                    default="pad_white",
                    tooltip="pad_white preserves the entire subject without cropping; center_crop matches WanVaceToVideo.",
                ),
                io.Conditioning.Input(
                    "vace_conditioning",
                    optional=True,
                    tooltip=(
                        "Optional UMT5 CONDITIONING (from CLIPTextEncode, even empty '') so vace_blocks "
                        "stay in their trained UMT5 space. Falls back to CoinVE's global_ctx if omitted."
                    ),
                ),
                io.Boolean.Input(
                    "use_masked_video_body",
                    default=False,
                    optional=True,
                    tooltip=(
                        "When true, builds VACE's video body from image with the masked region grayed out "
                        "(0.5) and vid_mask=1 inside the mask / 0 outside, instead of an all-gray neutral body. "
                        "Requires connecting image (e.g. CoinVEEncode.image)."
                    ),
                ),
                io.Image.Input(
                    "image",
                    optional=True,
                    tooltip="Optional source video frames (CoinVEEncode.image or raw frames), used only when use_masked_video_body=true.",
                ),
            ],
            outputs=[
                io.Model.Output(id="model", display_name="model"),
                io.Latent.Output(id="latent", display_name="latent"),
                io.Int.Output(id="trim_latent", display_name="trim_latent"),
            ],
        )

    @classmethod
    def _fit_ref_image(cls, img_hwc: torch.Tensor, target_h: int, target_w: int, mode: str) -> torch.Tensor:
        arr = (
            (img_hwc[:, :, :3].detach().cpu().float().clamp(0.0, 1.0).numpy() * 255.0)
            .round()
            .clip(0, 255)
            .astype("uint8")
        )
        pil = Image.fromarray(arr, mode="RGB")
        if mode == "pad_white":
            pil = ImageOps.pad(pil, (target_w, target_h), color=(255, 255, 255), centering=(0.5, 0.5))
        elif mode == "center_crop":
            pil = ImageOps.fit(pil, (target_w, target_h), centering=(0.5, 0.5))
        else:
            raise ValueError(f"Unknown ref_fit_mode: {mode!r}")
        return torch.from_numpy(np.asarray(pil, dtype=np.float32) / 255.0).unsqueeze(0)

    @classmethod
    def _align_source_video(
        cls,
        image: torch.Tensor,
        num_frames: int,
        target_h: int,
        target_w: int,
    ) -> torch.Tensor:
        if image.ndim != 4 or image.shape[0] < num_frames:
            raise ValueError(
                f"image must be [T, H, W, 3] with T >= {num_frames} for use_masked_video_body=true "
                f"(got shape {tuple(image.shape)})."
            )
        src = image[:num_frames, :, :, :3].detach().cpu().float().clamp(0.0, 1.0)
        if src.shape[1] == target_h and src.shape[2] == target_w:
            return src
        out_np: list[np.ndarray] = []
        for i in range(num_frames):
            arr = (src[i].numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
            pil = crop_and_resize_pil(Image.fromarray(arr, mode="RGB"), target_h, target_w)
            out_np.append(np.asarray(pil, dtype=np.float32) / 255.0)
        return torch.from_numpy(np.stack(out_np, axis=0))

    @classmethod
    def execute(
        cls,
        model: Any,
        vae: Any,
        coinve_data: dict[str, Any],
        reference_images: torch.Tensor,
        vace_strength: float,
        ref_fit_mode: str,
        vace_conditioning: Any = None,
        use_masked_video_body: bool = False,
        image: torch.Tensor | None = None,
    ) -> io.NodeOutput:
        patched = model.clone()
        if not isinstance(patched.model.diffusion_model, VaceWanModel):
            raise TypeError(
                "CoinVEApplyVACE requires a VaceWanModel. Load Wan2.1-T2V-14B together with "
                "Wan2_1-VACE-module-14B_fp8_e4m3fn_scaled_KJ.safetensors via KJNodes DiffusionModelLoaderKJ."
            )

        base_kwargs = patched.get_attachment("coinve_wrapper_kwargs")
        if base_kwargs is None:
            raise ValueError(
                "CoinVEApplyVACE must be connected AFTER CoinVE Apply Adapter & Residual Attention."
            )

        if reference_images.ndim != 4 or reference_images.shape[0] < 1:
            raise ValueError(f"Expected reference_images [N, H, W, C], got shape {tuple(reference_images.shape)}")

        num_frames = int(coinve_data["num_frames"])
        height = int(coinve_data["height"])
        width = int(coinve_data["width"])
        t_lat = ((num_frames - 1) // 4) + 1
        n_ref = int(reference_images.shape[0])

        # 1. Encode each reference image as a clean prepended VACE frame ([1, 32, 1, H/8, W/8]).
        ref_lat_chunks: list[torch.Tensor] = []
        for i in range(n_ref):
            ref_img = cls._fit_ref_image(reference_images[i], height, width, ref_fit_mode)
            ref_raw = vae.encode(ref_img).detach().cpu().float()
            ref_norm = patched.model.process_latent_in(ref_raw)
            ref_32 = torch.cat([ref_norm, torch.zeros_like(ref_norm)], dim=1)
            ref_lat_chunks.append(ref_32)
        refs_32 = torch.cat(ref_lat_chunks, dim=2)  # [1, 32, n_ref, H/8, W/8]

        # 2. Video body: neutral all-gray (default) OR masked background + 0.5 gray inside mask (object removal).
        body_mask_mean = 1.0
        if use_masked_video_body:
            if image is None:
                raise ValueError(
                    "use_masked_video_body=True requires connecting CoinVEEncode.image "
                    "(or the source video frames) to the image input."
                )
            src_vid = cls._align_source_video(image, num_frames, height, width)
            m_vid = (
                process_mask_entries_to_grid(
                    base_kwargs["mask_entries"],
                    (num_frames, height, width),
                    mode=base_kwargs["mask_postprocess_mode"],
                    threshold=base_kwargs["mask_threshold"],
                    floor=0.0,
                    dilate_px=0,
                    interpolate_mode=base_kwargs["interpolate_mode"],
                )
                .max(dim=0)
                .values.clamp(0.0, 1.0)
            )
            body_mask_mean = float(m_vid.mean().item())
            m_col = m_vid.unsqueeze(-1)
            # Keep unmasked pixels in inactive; zero out masked pixels to 0.5 gray in both inactive and reactive
            # so the removed subject silhouette does not leak into VACE's reactive stream.
            inactive_px = (src_vid - 0.5) * (1.0 - m_col) + 0.5
            reactive_px = torch.full_like(src_vid, 0.5)
            inactive_norm = patched.model.process_latent_in(vae.encode(inactive_px).detach().cpu().float())
            reactive_norm = patched.model.process_latent_in(vae.encode(reactive_px).detach().cpu().float())
            video_32 = torch.cat([inactive_norm, reactive_norm], dim=1)  # [1, 32, t_lat, H/8, W/8]
            vf = torch.cat([refs_32, video_32], dim=2)  # [1, 32, n_ref + t_lat, H/8, W/8]
            h_lat, w_lat = int(vf.shape[3]), int(vf.shape[4])
            m_px = (
                m_vid.view(num_frames, h_lat, 8, w_lat, 8)
                .permute(2, 4, 0, 1, 3)
                .reshape(64, num_frames, h_lat, w_lat)
            )
            vid_mask = F.interpolate(m_px.unsqueeze(0), size=(t_lat, h_lat, w_lat), mode="nearest-exact")
        else:
            gray_video = torch.full((num_frames, height, width, 3), 0.5, dtype=torch.float32)
            gray_raw = vae.encode(gray_video).detach().cpu().float()
            gray_norm = patched.model.process_latent_in(gray_raw)
            video_32 = torch.cat([gray_norm, gray_norm], dim=1)  # [1, 32, t_lat, H/8, W/8]
            vf = torch.cat([refs_32, video_32], dim=2)  # [1, 32, n_ref + t_lat, H/8, W/8]
            h_lat, w_lat = int(vf.shape[3]), int(vf.shape[4])
            vid_mask = torch.ones((1, 64, t_lat, h_lat, w_lat), dtype=torch.float32)

        ref_mask = torch.zeros((1, 64, n_ref, h_lat, w_lat), dtype=torch.float32)
        vace_context = torch.cat([vf, torch.cat([ref_mask, vid_mask], dim=2)], dim=1)  # [1, 96, n_ref + t_lat, H/8, W/8]

        vace_text_cond: torch.Tensor | None = None
        if vace_conditioning is not None and len(vace_conditioning) > 0:
            vace_text_cond = vace_conditioning[0][0].detach().cpu()
        else:
            logger.warning(
                "[CoinVE-Edit] vace_conditioning not connected; falling back to CoinVE global_ctx "
                "for vace_blocks (connecting UMT5 CLIPTextEncode is recommended for better fidelity)."
            )

        wrapper_kwargs = dict(base_kwargs)
        wrapper_kwargs["vace_state"] = {
            "vace_context": vace_context,
            "vace_strength": float(vace_strength),
            "vace_text_cond": vace_text_cond,
            "num_ref_frames": n_ref,
        }
        wrapper = make_coinve_diffusion_wrapper(**wrapper_kwargs)
        patched.set_attachments("coinve_wrapper_kwargs", wrapper_kwargs)
        patched.remove_wrappers_with_key(
            comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL,
            "coinve_edit",
        )
        patched.add_wrapper_with_key(
            comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL,
            "coinve_edit",
            wrapper,
        )

        out_latent = {
            "samples": torch.zeros(
                (1, 16, n_ref + t_lat, h_lat, w_lat),
                device=comfy.model_management.intermediate_device(),
            )
        }
        logger.info(
            "[CoinVE-Edit] Attached VACE reference: n_ref=%d, t_lat=%d -> total=%d, strength=%.2f, fit=%s, umt5=%s, masked_body=%s (mask_mean=%.3f)",
            n_ref,
            t_lat,
            n_ref + t_lat,
            vace_strength,
            ref_fit_mode,
            vace_text_cond is not None,
            use_masked_video_body,
            body_mask_mean,
        )
        return io.NodeOutput(patched, out_latent, n_ref)


class CoinVEExtractMask(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="CoinVEExtractMask",
            display_name="CoinVE Extract Instruction Mask",
            category="video/CoinVE-Edit",
            description="Extracts one per-instruction predicted mask and overlay preview from COINVE_DATA.",
            inputs=[
                CoinVEDataType.Input("coinve_data"),
                io.Image.Input("image"),
                io.Int.Input("index", default=0, min=0, max=15, step=1),
                io.Combo.Input("mask_postprocess", options=["sigmoid", "binary", "none"], default="sigmoid"),
                io.Float.Input("mask_threshold", default=0.5, min=0.0, max=1.0, step=0.01),
                io.Int.Input("mask_dilate_px", default=0, min=0, max=16, step=1),
                io.Float.Input("overlay_alpha", default=0.55, min=0.0, max=1.0, step=0.05),
            ],
            outputs=[
                io.Mask.Output(id="mask", display_name="mask"),
                io.Image.Output(id="overlay", display_name="overlay"),
                io.String.Output(id="prompt", display_name="prompt"),
            ],
        )

    @classmethod
    def execute(
        cls,
        coinve_data: dict[str, Any],
        image: torch.Tensor,
        index: int,
        mask_postprocess: str,
        mask_threshold: float,
        mask_dilate_px: int,
        overlay_alpha: float,
    ) -> io.NodeOutput:
        entries = coinve_data.get("mask_entries")
        prompts = coinve_data["prompts"]
        if entries is not None:
            k_count = len(entries)
            idx = min(max(index, 0), k_count - 1)
            entry = entries[idx]
            data = entry["data"]
            is_probs = bool(entry.get("is_probs", False))
        else:
            logits = coinve_data["mask_logits"]
            k_count = logits.shape[0]
            idx = min(max(index, 0), k_count - 1)
            data = logits[idx]
            is_probs = False

        proc = postprocess_mask(
            data.unsqueeze(0),
            mode=mask_postprocess,
            threshold=mask_threshold,
            dilate_px=mask_dilate_px,
            is_probs=is_probs,
        )
        t_frames, h, w = image.shape[0], image.shape[1], image.shape[2]
        mask_kthw = upsample_masks_to_video(proc, t_frames, h, w)
        rgb = tuple(int(c) for c in MASK_COLORS[idx % len(MASK_COLORS)].tolist())
        overlay = render_masks_overlay(image, mask_kthw, alpha=overlay_alpha, single_color_rgb=rgb)
        return io.NodeOutput(mask_kthw[0], overlay, prompts[idx])


class CoinVEExtension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [
            CoinVEQwenVLLoader,
            CoinVEEditRegions,
            CoinVEEncode,
            CoinVEApplyModel,
            CoinVEApplyVACE,
            CoinVEExtractMask,
        ]


async def comfy_entrypoint() -> CoinVEExtension:
    return CoinVEExtension()
