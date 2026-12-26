"""Lazy safetensors loading and key remapping for CoinVE-Edit checkpoints."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open

import folder_paths

COINVE_FOLDER_NAME = "coinve"
_REGISTERED = False


def ensure_coinve_folder() -> None:
    """Register models/coinve with ComfyUI folder_paths if not already present."""
    global _REGISTERED
    if _REGISTERED:
        return
    base_coinve = os.path.join(folder_paths.models_dir, COINVE_FOLDER_NAME)
    if COINVE_FOLDER_NAME not in folder_paths.folder_names_and_paths:
        folder_paths.add_model_folder_path(COINVE_FOLDER_NAME, base_coinve)
    # Also scan loras so users who drop the file into models/loras can select it.
    for p in folder_paths.get_folder_paths("loras"):
        folder_paths.add_model_folder_path(COINVE_FOLDER_NAME, p)
    _REGISTERED = True


def list_coinve_checkpoints() -> list[str]:
    """List .safetensors checkpoints visible under models/coinve and models/loras."""
    ensure_coinve_folder()
    items = folder_paths.get_filename_list(COINVE_FOLDER_NAME)
    # Prefer filenames containing 'coinve' at the top for convenience.
    items = sorted(items, key=lambda n: (0 if "coinve" in n.lower() else 1, n.lower()))
    return items if items else ["(place coinve_edit_composite_vllm256_dit128.safetensors in models/coinve)"]


def resolve_coinve_checkpoint(checkpoint_name: str, custom_path: str = "") -> str:
    """Resolve checkpoint from custom absolute path or ComfyUI models/coinve / models/loras."""
    custom_path = (custom_path or "").strip()
    if custom_path:
        p = Path(custom_path).expanduser()
        if not p.is_file():
            raise FileNotFoundError(f"CoinVE custom checkpoint not found: {p}")
        return str(p)

    ensure_coinve_folder()
    path = folder_paths.get_full_path(COINVE_FOLDER_NAME, checkpoint_name)
    if path is None or not os.path.isfile(path):
        raise FileNotFoundError(
            f"CoinVE checkpoint {checkpoint_name!r} not found. "
            f"Place it in {os.path.join(folder_paths.models_dir, COINVE_FOLDER_NAME)} "
            f"or set custom_checkpoint_path."
        )
    return path


def load_prefixed_tensors(ckpt_path: str, prefixes: tuple[str, ...]) -> dict[str, torch.Tensor]:
    """Lazily read only tensors matching prefixes from a safetensors checkpoint."""
    result: dict[str, torch.Tensor] = {}
    with safe_open(ckpt_path, framework="pt", device="cpu") as f:
        for key in f.keys():
            if key.startswith(prefixes):
                result[key] = f.get_tensor(key)
    return result


def scalar_int(sd: dict[str, torch.Tensor], keys: tuple[str, ...], default: int) -> int:
    for k in keys:
        if k in sd:
            return int(sd[k].item())
    return int(default)


def scalar_float(sd: dict[str, torch.Tensor], keys: tuple[str, ...], default: float) -> float:
    for k in keys:
        if k in sd:
            return float(sd[k].item())
    return float(default)


def extract_mask_head_config(sd: dict[str, torch.Tensor]) -> dict[str, Any]:
    """Read MaskHead architecture metadata stored inside the CoinVE checkpoint."""
    return {
        "hidden": scalar_int(sd, ("mask_predictor_config.hidden", "mask_config.hidden"), 256),
        "num_layers": scalar_int(sd, ("mask_predictor_config.layers", "mask_config.layers"), 2),
        "num_heads": scalar_int(sd, ("mask_predictor_config.heads", "mask_config.heads"), 8),
        "num_query": scalar_int(sd, ("mask_predictor_config.num_query", "mask_config.num_query"), 4),
        "use_grid_pe": not bool(
            scalar_int(sd, ("mask_predictor_config.no_grid_pe", "mask_config.no_grid_pe"), 0)
        ),
        "max_t_v": scalar_int(sd, ("mask_predictor_config.max_t_v", "mask_config.max_t_v"), 64),
        "max_h_v": scalar_int(sd, ("mask_predictor_config.max_h_v", "mask_config.max_h_v"), 64),
        "max_w_v": scalar_int(sd, ("mask_predictor_config.max_w_v", "mask_config.max_w_v"), 64),
        "use_prompt_ctx": bool(
            scalar_int(sd, ("mask_predictor_config.use_prompt_ctx", "mask_config.use_prompt_ctx"), 1)
        ),
        "ctx_dim": scalar_int(sd, ("mask_predictor_config.ctx_dim", "mask_config.ctx_dim"), 5120),
    }


def extract_dit_lora_pairs(dit_sd: dict[str, torch.Tensor]) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """Map CoinVE DiT LoRA keys -> ComfyUI WanModel parameter keys.

    CoinVE stores:
      dit.blocks.{i}.cross_attn.orig.{q,k,v,o}.lora_{A,B}.default.weight
      dit.blocks.{i}.self_attn.{q,k,v,o}.lora_{A,B}.default.weight
      dit.blocks.{i}.ffn.{0,2}.lora_{A,B}.default.weight
    ComfyUI WanModel expects:
      diffusion_model.blocks.{i}.{cross_attn,self_attn,ffn}.{...}.weight
    """
    pairs: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for key, tensor in dit_sd.items():
        if not key.endswith(".lora_B.default.weight"):
            continue
        key_a = key.replace(".lora_B.default.weight", ".lora_A.default.weight")
        if key_a not in dit_sd:
            continue
        base = key[: -len(".lora_B.default.weight")]
        if base.startswith("dit."):
            base = base[len("dit."):]
        base = base.replace(".cross_attn.orig.", ".cross_attn.")
        comfy_key = f"diffusion_model.{base}.weight"
        pairs[comfy_key] = (tensor, dit_sd[key_a])
    return pairs


def extract_residual_alphas(sd: dict[str, torch.Tensor]) -> list[float]:
    """Return ordered per-block residual_alpha list from checkpoint."""
    indexed: list[tuple[int, float]] = []
    prefix = "residual_attention_module.layers."
    suffix = ".residual_alpha"
    for key, val in sd.items():
        if key.startswith(prefix) and key.endswith(suffix):
            idx_str = key[len(prefix) : -len(suffix)]
            if idx_str.isdigit():
                indexed.append((int(idx_str), float(val.float().item())))
    indexed.sort(key=lambda item: item[0])
    return [v for _, v in indexed]
