"""Residual composite cross-attention & vae_condition wrapper for ComfyUI WanModel.

Uses WrappersMP.DIFFUSION_MODEL so the base WanModel (BF16 or FP8) is never mutated
and ComfyUI's native ModelPatcher LoRA patching + optimized_attention keep working.
"""
from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

import comfy.ldm.common_dit
import comfy.model_management
import comfy.patcher_extension
from comfy.ldm.modules.attention import AttentionTensorContainer, optimized_attention
from comfy.ldm.wan.model import VaceWanModel, WanModel, modulate, repeat_e, sinusoidal_embedding_1d

from .mask_head import postprocess_mask, process_mask_entries_to_grid, resample_mask_to_latent_grid


def _apply_residual_cross_attn(
    cross_attn: Any,
    x_norm: torch.Tensor,
    global_ctx: torch.Tensor,
    local_contexts: torch.Tensor | None,
    q_mask: torch.Tensor | None,
    alpha: float,
    residual_mode: str,
    transformer_options: dict[str, Any],
    eps: float = 1e-6,
    sparse_indices: dict[str, Any] | None = None,
) -> torch.Tensor:
    q = cross_attn.norm_q(cross_attn.q(x_norm))
    k_g = cross_attn.norm_k(cross_attn.k(global_ctx))
    v_g = cross_attn.v(global_ctx)

    out = optimized_attention(
        AttentionTensorContainer(q),
        AttentionTensorContainer(k_g),
        AttentionTensorContainer(v_g),
        heads=cross_attn.num_heads,
        preferred_attention=cross_attn.comfy_attention,
        transformer_options=transformer_options,
    )

    if local_contexts is not None and q_mask is not None and alpha != 0.0:
        b, k_count, _, _ = local_contexts.shape
        if b == 1 and sparse_indices is not None:
            union_idx: torch.Tensor = sparse_indices["union"]
            if union_idx.numel() > 0:
                if int(union_idx[-1].item()) >= q.shape[1]:
                    raise RuntimeError(
                        f"sparse union index out of bounds ({int(union_idx[-1].item())} >= {q.shape[1]})"
                    )
                per_inst_local: list[torch.Tensor] = sparse_indices["per_inst_local"]
                per_inst_weights: list[torch.Tensor] = sparse_indices["per_inst_weights"]
                q_union = q.index_select(1, union_idx)
                m_union = union_idx.numel()
                local_sum = torch.zeros(
                    (1, m_union, out.shape[-1]),
                    device=out.device,
                    dtype=out.dtype,
                )
                weight_sum = torch.zeros(
                    (1, m_union, 1),
                    device=out.device,
                    dtype=torch.float32,
                )

                for i in range(k_count):
                    loc_idx = per_inst_local[i]
                    if loc_idx.numel() == 0:
                        continue
                    ctx_i = local_contexts[:, i].to(device=q.device, dtype=global_ctx.dtype)
                    k_i = cross_attn.norm_k(cross_attn.k(ctx_i))
                    v_i = cross_attn.v(ctx_i)
                    q_sub = q_union if loc_idx.numel() == m_union else q_union.index_select(1, loc_idx)
                    out_i = optimized_attention(
                        AttentionTensorContainer(q_sub),
                        AttentionTensorContainer(k_i),
                        AttentionTensorContainer(v_i),
                        heads=cross_attn.num_heads,
                        preferred_attention=cross_attn.comfy_attention,
                        transformer_options=transformer_options,
                    )
                    w_sub_f = per_inst_weights[i]
                    w_sub = w_sub_f.to(dtype=out_i.dtype)
                    if loc_idx.numel() == m_union:
                        local_sum.addcmul_(out_i, w_sub)
                        weight_sum.add_(w_sub_f)
                    else:
                        local_sum.index_add_(1, loc_idx, out_i * w_sub)
                        weight_sum.index_add_(1, loc_idx, w_sub_f)
                    del out_i

                denom = weight_sum.clamp(min=eps).to(dtype=local_sum.dtype)
                coverage = weight_sum.clamp(0.0, 1.0).to(dtype=local_sum.dtype)
                local_sum.div_(denom)
                out_union = out.index_select(1, union_idx)
                if residual_mode == "replace_delta":
                    local_sum.sub_(out_union)
                    out_union.addcmul_(local_sum, coverage, value=alpha)
                elif residual_mode == "additive":
                    out_union.addcmul_(local_sum, coverage, value=alpha)
                else:
                    raise ValueError(f"Unknown residual_mode: {residual_mode!r}")
                out = out.index_copy(1, union_idx, out_union)
                del local_sum, weight_sum, out_union
        else:
            # Dense fallback for batch_size > 1 (uses in-place accumulation to cut transient VRAM).
            if q_mask.shape[0] != b or q_mask.shape[1] != k_count or q_mask.shape[2] != q.shape[1]:
                raise RuntimeError(
                    f"q_mask shape {tuple(q_mask.shape)} incompatible with "
                    f"local_contexts {tuple(local_contexts.shape)} and q {tuple(q.shape)}"
                )
            local_sum: torch.Tensor | None = None
            weight_sum: torch.Tensor | None = None
            for i in range(k_count):
                ctx_i = local_contexts[:, i].to(device=q.device, dtype=global_ctx.dtype)
                w_i_f = q_mask[:, i].to(device=q.device, dtype=torch.float32)
                w_i = w_i_f.to(dtype=out.dtype)
                k_i = cross_attn.norm_k(cross_attn.k(ctx_i))
                v_i = cross_attn.v(ctx_i)
                out_i = optimized_attention(
                    AttentionTensorContainer(q),
                    AttentionTensorContainer(k_i),
                    AttentionTensorContainer(v_i),
                    heads=cross_attn.num_heads,
                    preferred_attention=cross_attn.comfy_attention,
                    transformer_options=transformer_options,
                )
                if local_sum is None:
                    local_sum = out_i.mul_(w_i)
                    weight_sum = w_i_f.clone()
                else:
                    local_sum.addcmul_(out_i, w_i)
                    weight_sum.add_(w_i_f)
                    del out_i

            if local_sum is not None and weight_sum is not None:
                denom = weight_sum.clamp(min=eps).to(dtype=local_sum.dtype)
                coverage = weight_sum.clamp(0.0, 1.0).to(dtype=local_sum.dtype)
                local_sum.div_(denom)
                if residual_mode == "replace_delta":
                    local_sum.sub_(out)
                    out.addcmul_(local_sum, coverage, value=alpha)
                elif residual_mode == "additive":
                    out.addcmul_(local_sum, coverage, value=alpha)
                else:
                    raise ValueError(f"Unknown residual_mode: {residual_mode!r}")

    return cross_attn.o(out)


def make_coinve_diffusion_wrapper(
    *,
    vae_cond_weight: torch.Tensor,
    vae_cond_bias: torch.Tensor | None,
    source_latent_raw: torch.Tensor,
    process_latent_in: Any,
    local_contexts: torch.Tensor,
    stage1_masks: torch.Tensor | None = None,
    mask_entries: list[dict[str, Any]] | None = None,
    layer_alphas: list[float],
    alpha_scale: float = 1.0,
    residual_mode: str = "replace_delta",
    mask_postprocess_mode: str = "sigmoid",
    mask_threshold: float = 0.5,
    mask_floor: float = 0.0,
    mask_dilate_px: int = 0,
    interpolate_mode: str = "trilinear",
    source_cond_strength: float = 1.0,
    source_cond_in_mask_scale: float = 1.0,
    vace_state: dict[str, Any] | None = None,
):
    """Build a WrappersMP.DIFFUSION_MODEL wrapper matching CoinVE's model_fn_wan_video.

    When vace_state is None, runs the exact core CoinVE-Edit path with zero overhead.
    When vace_state is provided (opt-in CoinVEApplyVACE), runs VaceWanModel's vace_blocks
    on prepended reference latent frames while shifting CoinVE's vae_condition and masks
    onto the trailing video frames.
    """
    if mask_entries is None:
        if stage1_masks is None:
            raise ValueError("Provide either mask_entries or stage1_masks.")
        processed_masks: torch.Tensor | None = postprocess_mask(
            stage1_masks,
            mode=mask_postprocess_mode,
            threshold=mask_threshold,
            floor=mask_floor,
            dilate_px=mask_dilate_px,
        ).detach().cpu()
    else:
        processed_masks = None

    src_lat_norm = process_latent_in(source_latent_raw.detach().cpu().float())
    local_ctx_cpu = local_contexts.detach().cpu()
    cached_q_mask: dict[tuple[int, int, int], torch.Tensor] = {}
    cached_sparse: dict[tuple[tuple[int, int, int], str], dict[str, Any]] = {}

    def _get_q_mask(grid_thw: tuple[int, int, int], batch_size: int) -> torch.Tensor:
        if grid_thw not in cached_q_mask:
            if mask_entries is not None:
                m_lat = process_mask_entries_to_grid(
                    mask_entries,
                    grid_thw,
                    mode=mask_postprocess_mode,
                    threshold=mask_threshold,
                    floor=mask_floor,
                    dilate_px=mask_dilate_px,
                    interpolate_mode=interpolate_mode,
                )
            else:
                assert processed_masks is not None
                m_lat = resample_mask_to_latent_grid(processed_masks, grid_thw, mode=interpolate_mode)
            k_count, t_l, h_l, w_l = m_lat.shape
            cached_q_mask[grid_thw] = m_lat.reshape(1, k_count, t_l * h_l * w_l, 1)
        q_mask = cached_q_mask[grid_thw]
        if batch_size > 1:
            q_mask = q_mask.expand(batch_size, -1, -1, -1)
        return q_mask

    def _get_sparse_indices(
        grid_thw: tuple[int, int, int],
        device: torch.device,
        token_offset: int = 0,
    ) -> dict[str, Any]:
        cache_key = (grid_thw, str(device), token_offset)
        if cache_key in cached_sparse:
            return cached_sparse[cache_key]
        q_mask_cpu = _get_q_mask(grid_thw, 1)  # [1, K, S, 1] float32
        k_count = q_mask_cpu.shape[1]
        union_mask = (q_mask_cpu[0, :, :, 0] > 0.0).any(dim=0)
        union_idx = torch.nonzero(union_mask, as_tuple=False).squeeze(-1)
        per_inst_local: list[torch.Tensor] = []
        per_inst_weights: list[torch.Tensor] = []
        for i in range(k_count):
            w_union = q_mask_cpu[0, i, union_idx, 0]
            loc_idx = torch.nonzero(w_union > 0.0, as_tuple=False).squeeze(-1)
            per_inst_local.append(loc_idx.to(device=device))
            per_inst_weights.append(w_union[loc_idx].view(1, -1, 1).to(device=device, dtype=torch.float32))
        shifted_union = (union_idx + token_offset) if token_offset > 0 else union_idx
        entry = {
            "union": shifted_union.to(device=device),
            "per_inst_local": per_inst_local,
            "per_inst_weights": per_inst_weights,
        }
        cached_sparse[cache_key] = entry
        return entry

    def coinve_diffusion_wrapper(
        executor: comfy.patcher_extension.WrapperExecutor,
        x: torch.Tensor,
        timestep: torch.Tensor,
        context: torch.Tensor,
        clip_fea: torch.Tensor | None = None,
        time_dim_concat: torch.Tensor | None = None,
        transformer_options: dict[str, Any] = {},
        **kwargs,
    ) -> torch.Tensor:
        model: WanModel = executor.class_obj
        if not isinstance(model, WanModel):
            raise TypeError(f"CoinVE-Edit expects a WanModel backbone, got {type(model).__name__}")

        bs, _c, t_orig, h_orig, w_orig = x.shape
        x = comfy.ldm.common_dit.pad_to_patch_size(x, model.patch_size)
        if time_dim_concat is not None:
            time_dim_concat = comfy.ldm.common_dit.pad_to_patch_size(time_dim_concat, model.patch_size)
            x = torch.cat([x, time_dim_concat], dim=2)
        t_len, h_len, w_len = x.shape[2], x.shape[3], x.shape[4]

        freqs = model.rope_encode(
            t_len, h_len, w_len, device=x.device, dtype=x.dtype, transformer_options=transformer_options
        )

        # Opt-in VACE reference frames prepended at temporal indices [0 .. n_ref-1].
        use_vace = vace_state is not None
        n_ref = int(vace_state["num_ref_frames"]) if use_vace else 0
        if use_vace:
            if not isinstance(model, VaceWanModel):
                raise TypeError(
                    f"CoinVEApplyVACE requires a VaceWanModel (loaded with Wan2_1-VACE-module-14B), "
                    f"got {type(model).__name__}."
                )
            if x.shape[2] <= n_ref:
                raise ValueError(
                    f"Expected sampling latent with > {n_ref} temporal frames for VACE ref prefix, "
                    f"got shape {tuple(x.shape)}. Use the latent output from CoinVEApplyVACE."
                )

        # Patchify + CoinVE source-video latent residual: x = patchify(x) + vae_condition(src) * sigma
        # When VACE prepends n_ref reference frames, inject source residual on video frames [n_ref:] only.
        x_patch = model.patch_embedding(x.float()).to(x.dtype)
        grid_sizes = x_patch.shape[2:]
        vid_grid_thw = (int(grid_sizes[0]) - n_ref, int(grid_sizes[1]), int(grid_sizes[2]))
        ref_token_len = n_ref * int(grid_sizes[1]) * int(grid_sizes[2])
        if source_cond_strength != 0.0:
            src_lat = src_lat_norm.to(device=x.device, dtype=torch.float32)
            src_lat = comfy.ldm.common_dit.pad_to_patch_size(src_lat, model.patch_size)
            expected_t = x.shape[2] - n_ref
            if src_lat.shape[2] != expected_t or src_lat.shape[3:] != x.shape[3:]:
                raise ValueError(
                    f"Source latent shape {tuple(src_lat.shape)} does not match expected video latent "
                    f"shape (B, C, {expected_t}, {x.shape[3]}, {x.shape[4]}). "
                    "Use empty_latent from CoinVEEncode (or latent from CoinVEApplyVACE when using VACE)."
                )
            if src_lat.shape[0] != bs:
                src_lat = src_lat.expand(bs, -1, -1, -1, -1)
            cond_w = comfy.model_management.cast_to(vae_cond_weight, dtype=torch.float32, device=x.device)
            cond_b = (
                comfy.model_management.cast_to(vae_cond_bias, dtype=torch.float32, device=x.device)
                if vae_cond_bias is not None
                else None
            )
            src_cond = F.conv3d(src_lat, cond_w, cond_b, stride=model.patch_size).to(x.dtype)
            in_mask_scale = max(0.0, min(1.0, float(source_cond_in_mask_scale)))
            if in_mask_scale < 1.0:
                q_m_cpu = _get_q_mask(vid_grid_thw, bs)
                union_m = (
                    q_m_cpu.max(dim=1)
                    .values.view(bs, 1, vid_grid_thw[0], vid_grid_thw[1], vid_grid_thw[2])
                    .clamp(0.0, 1.0)
                )
                cond_scale = (1.0 - union_m * (1.0 - in_mask_scale)).to(device=x.device, dtype=x.dtype)
                src_cond = src_cond * cond_scale
            # ComfyUI ModelSamplingDiscreteFlow passes timestep = sigma * 1000.0 for WAN21.
            sigma = (timestep.float() / 1000.0).to(device=x.device, dtype=x.dtype).view(-1, 1, 1, 1, 1)
            if n_ref > 0:
                x_patch[:, :, n_ref:, :, :] = x_patch[:, :, n_ref:, :, :] + src_cond * (
                    sigma * float(source_cond_strength)
                )
            else:
                x_patch = x_patch + src_cond * (sigma * float(source_cond_strength))

        tf_opts = dict(transformer_options)
        tf_opts["grid_sizes"] = grid_sizes
        tf_opts["total_blocks"] = len(model.blocks)
        tf_opts["block_type"] = "double"

        tokens = x_patch.flatten(2).transpose(1, 2)
        x_orig = tokens if use_vace else None

        # Time embeddings (matches WanModel.forward_orig).
        e = model.time_embedding(
            sinusoidal_embedding_1d(model.freq_dim, timestep.flatten()).to(dtype=tokens.dtype)
        )
        e = e.reshape(timestep.shape[0], -1, e.shape[-1])
        e0 = model.time_projection(e).unflatten(2, (6, model.dim))

        # IMPORTANT: Do NOT run model.text_embedding(context). CoinVE's mllm.connector
        # already outputs 5120-dim embeddings directly into cross-attention.
        if context.shape[-1] != model.dim:
            raise ValueError(
                f"CoinVE context dim {context.shape[-1]} != WanModel dim {model.dim}. "
                "Make sure you are using Wan2.1-T2V-14B (dim=5120) and conditioning from CoinVEEncode."
            )
        global_ctx = context.to(device=tokens.device, dtype=tokens.dtype)

        local_ctx = local_ctx_cpu.to(device=tokens.device, dtype=tokens.dtype)
        if local_ctx.shape[0] != bs:
            local_ctx = local_ctx.expand(bs, -1, -1, -1)
        q_mask = _get_q_mask(vid_grid_thw, bs)
        sparse_indices = _get_sparse_indices(vid_grid_thw, tokens.device, token_offset=ref_token_len) if bs == 1 else None
        if bs > 1:
            q_mask = q_mask.to(device=tokens.device, dtype=tokens.dtype)
            if ref_token_len > 0:
                ref_pad = torch.zeros(
                    (bs, q_mask.shape[1], ref_token_len, 1),
                    device=tokens.device,
                    dtype=tokens.dtype,
                )
                q_mask = torch.cat([ref_pad, q_mask], dim=2)

        # Optional VACE patchified context & UMT5 conditioning (separate from CoinVE Qwen3-VL context).
        vace_c: torch.Tensor | None = None
        vace_ctx_emb: torch.Tensor | None = None
        vace_strength = 0.0
        if use_vace and vace_state is not None:
            vace_strength = float(vace_state["vace_strength"])
            vace_lat = vace_state["vace_context"].to(device=tokens.device, dtype=torch.float32)
            if vace_lat.shape[0] != bs:
                vace_lat = vace_lat.expand(bs, -1, -1, -1, -1)
            vace_c = model.vace_patch_embedding(vace_lat).to(tokens.dtype).flatten(2).transpose(1, 2)
            raw_vace_text = vace_state.get("vace_text_cond")
            if raw_vace_text is not None:
                vt = raw_vace_text.to(device=tokens.device, dtype=tokens.dtype)
                if vt.shape[0] != bs:
                    vt = vt.expand(bs, -1, -1)
                vace_ctx_emb = model.text_embedding(vt)
            else:
                vace_ctx_emb = global_ctx

        num_blocks = len(model.blocks)
        if len(layer_alphas) != num_blocks:
            raise ValueError(
                f"Expected {num_blocks} residual_alpha values for WanModel, got {len(layer_alphas)}."
            )

        for i, block in enumerate(model.blocks):
            tf_opts["block_index"] = i
            if e0.ndim < 4:
                mod = (
                    comfy.model_management.cast_to(block.modulation, dtype=tokens.dtype, device=tokens.device) + e0
                ).chunk(6, dim=1)
            else:
                mod = (
                    comfy.model_management.cast_to(
                        block.modulation, dtype=tokens.dtype, device=tokens.device
                    ).unsqueeze(0)
                    + e0
                ).unbind(2)

            tokens = tokens.contiguous()
            y_sa = block.self_attn(
                modulate(tokens, block.norm1, mod[0], mod[1]),
                freqs,
                transformer_options=tf_opts,
            )
            tokens = torch.addcmul(tokens, y_sa, repeat_e(mod[2], tokens))
            del y_sa

            eff_alpha = float(layer_alphas[i]) * float(alpha_scale)
            ca_out = _apply_residual_cross_attn(
                cross_attn=block.cross_attn,
                x_norm=block.norm3(tokens),
                global_ctx=global_ctx,
                local_contexts=local_ctx,
                q_mask=q_mask,
                alpha=eff_alpha,
                residual_mode=residual_mode,
                transformer_options=tf_opts,
                sparse_indices=sparse_indices,
            )
            tokens = tokens + ca_out

            y_ffn = block.ffn(modulate(tokens, block.norm2, mod[3], mod[4]))
            tokens = torch.addcmul(tokens, y_ffn, repeat_e(mod[5], tokens))

            if vace_c is not None and vace_strength != 0.0:
                ii = model.vace_layers_mapping.get(i, None)
                if ii is not None:
                    c_skip, vace_c = model.vace_blocks[ii](
                        vace_c,
                        x=x_orig,
                        e=e0,
                        freqs=freqs,
                        context=vace_ctx_emb,
                        context_img_len=None,
                        transformer_options=tf_opts,
                    )
                    tokens = tokens + c_skip * vace_strength
                    del c_skip

        out = model.head(tokens, e)
        out = model.unpatchify(out, grid_sizes)
        return out[:, :, :t_orig, :h_orig, :w_orig]

    return coinve_diffusion_wrapper
