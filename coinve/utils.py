"""Shared utilities for CoinVE-Edit ComfyUI nodes."""
from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import Image
from torchvision.transforms import InterpolationMode

SYSTEM_PROMPT = (
    "You will be given an image and instruction. Please describe the content "
    "of the image in detail based on instruction in your own words."
)

QUERY_TOKEN = "<|object_ref_start|>"

MASK_COLORS = np.asarray(
    [
        (255, 64, 64),
        (64, 192, 255),
        (64, 255, 128),
        (255, 208, 64),
        (192, 96, 255),
        (255, 128, 64),
        (96, 128, 255),
        (255, 96, 192),
    ],
    dtype=np.float32,
)


def quantize_4kp1(n: int) -> int:
    """Quantize frame count down to the largest 4k+1 <= n."""
    if n < 1:
        return 0
    return n - ((n - 1) % 4)


def parse_prompts_list(prompts_text: str) -> list[str]:
    """Collect ordered non-empty editing instructions from newline-separated text."""
    return [line.strip() for line in (prompts_text or "").splitlines() if line.strip()]


def normalize_user_mask(
    mask: torch.Tensor,
    num_frames: int,
    height: int,
    width: int,
) -> torch.Tensor:
    """Normalize a ComfyUI MASK ([H, W] or [T, H, W]) to [num_frames, height, width] in [0, 1]."""
    m = mask.detach().cpu().float()
    if m.ndim == 2:
        m = m.unsqueeze(0)
    elif m.ndim == 4 and m.shape[1] == 1:
        m = m.squeeze(1)
    elif m.ndim != 3:
        raise ValueError(f"Expected MASK tensor [H, W] or [T, H, W], got shape {tuple(m.shape)}")

    m = m.clamp(0.0, 1.0)
    t_m, h_m, w_m = m.shape
    if t_m == 1 and num_frames > 1:
        m = m.expand(num_frames, h_m, w_m).contiguous()
        t_m = num_frames

    if t_m == num_frames:
        if h_m != height or w_m != width:
            # Match crop_and_resize_pil() geometry (scale-to-cover + center crop) so masks
            # derived from uncropped source frames stay pixel-aligned after div-32 resizing.
            scale = max(width / w_m, height / h_m)
            scaled_h = max(height, round(h_m * scale))
            scaled_w = max(width, round(w_m * scale))
            m = F.interpolate(
                m.unsqueeze(1),
                size=(scaled_h, scaled_w),
                mode="bilinear",
                align_corners=False,
            ).squeeze(1)
            top = (scaled_h - height) // 2
            left = (scaled_w - width) // 2
            m = m[:, top : top + height, left : left + width]
    else:
        scale = max(width / w_m, height / h_m)
        scaled_h = max(height, round(h_m * scale))
        scaled_w = max(width, round(w_m * scale))
        m = F.interpolate(
            m.unsqueeze(0).unsqueeze(0),
            size=(num_frames, scaled_h, scaled_w),
            mode="trilinear",
            align_corners=False,
        )[0, 0]
        top = (scaled_h - height) // 2
        left = (scaled_w - width) // 2
        m = m[:, top : top + height, left : left + width]
    return m.clamp(0.0, 1.0)


def build_global_prompt(
    prompts: Sequence[str],
    fmt: str = "concat",
    separator: str = ", ",
    prefix: str = "",
) -> str:
    """Join per-instruction prompts identically to CoinVE-Edit training/inference."""
    if fmt == "concat":
        body = separator.join(prompts)
    elif fmt == "numbered":
        body = "\n".join(f"{i + 1}. {p}" for i, p in enumerate(prompts))
    else:
        raise ValueError(f"Unknown global_prompt_format: {fmt!r}")
    return f"{prefix}{body}" if prefix else body


def compute_resized_hw(
    width: int,
    height: int,
    max_pixels: int = 921600,
    height_div: int = 32,
    width_div: int = 32,
) -> tuple[int, int]:
    """Mirror DiffSynth ImageCropAndResize.get_height_width()."""
    area = width * height
    if max_pixels > 0 and area > max_pixels:
        scale = (area / max_pixels) ** 0.5
        height, width = int(height / scale), int(width / scale)
    target_h = max(height_div, (height // height_div) * height_div)
    target_w = max(width_div, (width // width_div) * width_div)
    return target_h, target_w


def crop_and_resize_pil(image: Image.Image, target_h: int, target_w: int) -> Image.Image:
    """Mirror DiffSynth ImageCropAndResize.crop_and_resize()."""
    width, height = image.size
    scale = max(target_w / width, target_h / height)
    resized = TF.resize(
        image,
        (round(height * scale), round(width * scale)),
        interpolation=InterpolationMode.BILINEAR,
    )
    return TF.center_crop(resized, (target_h, target_w))


def images_tensor_to_resized_pil(
    images: torch.Tensor,
    max_frames: int = 49,
    max_pixels: int = 921600,
    div_factor: int = 32,
) -> tuple[list[Image.Image], torch.Tensor]:
    """Convert ComfyUI IMAGE [T, H, W, C] to quantized 4k+1 resized PIL list + tensor."""
    if images.ndim != 4:
        raise ValueError(f"Expected IMAGE tensor [T, H, W, C], got shape {tuple(images.shape)}")
    t_raw, h_raw, w_raw, _ = images.shape
    t_cap = min(t_raw, max_frames) if max_frames > 0 else t_raw
    t_dit = quantize_4kp1(t_cap)
    if t_dit < 5:
        raise ValueError(
            f"CoinVE-Edit requires at least 5 frames after 4k+1 quantization "
            f"(got {t_raw} input frames, max_frames={max_frames} -> t_dit={t_dit})."
        )

    target_h, target_w = compute_resized_hw(
        width=w_raw,
        height=h_raw,
        max_pixels=max_pixels,
        height_div=div_factor,
        width_div=div_factor,
    )

    rgb = images[:t_dit, :, :, :3].detach().cpu().float().clamp(0.0, 1.0)
    pil_frames: list[Image.Image] = []
    out_np: list[np.ndarray] = []
    for i in range(t_dit):
        arr = (rgb[i].numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
        pil = crop_and_resize_pil(Image.fromarray(arr, mode="RGB"), target_h, target_w)
        pil_frames.append(pil)
        out_np.append(np.asarray(pil, dtype=np.float32) / 255.0)

    out_tensor = torch.from_numpy(np.stack(out_np, axis=0))
    return pil_frames, out_tensor


def upsample_masks_to_video(
    stage1_masks: torch.Tensor,
    num_frames: int,
    height: int,
    width: int,
) -> torch.Tensor:
    """Trilinearly resample patch-grid masks [K, T_v, H_v, W_v] -> [K, T, H, W] in [0, 1]."""
    if stage1_masks.ndim != 4:
        raise ValueError(f"Expected masks [K, T_v, H_v, W_v], got {tuple(stage1_masks.shape)}")
    return (
        F.interpolate(
            stage1_masks.detach().cpu().float().unsqueeze(1),
            size=(num_frames, height, width),
            mode="trilinear",
            align_corners=False,
        )
        .squeeze(1)
        .clamp(0.0, 1.0)
    )


def render_masks_overlay(
    source_images: torch.Tensor,
    masks_kthw: torch.Tensor,
    alpha: float = 0.55,
    single_color_rgb: tuple[int, int, int] | None = None,
) -> torch.Tensor:
    """Overlay [K, T, H, W] masks onto ComfyUI IMAGE [T, H, W, 3]."""
    t = min(source_images.shape[0], masks_kthw.shape[1])
    src = source_images[:t, :, :, :3].detach().cpu().float().clamp(0.0, 1.0)
    masks = masks_kthw[:, :t].detach().cpu().float().clamp(0.0, 1.0)
    k = masks.shape[0]

    if single_color_rgb is not None:
        colors = np.asarray([single_color_rgb], dtype=np.float32) / 255.0
        colors = np.repeat(colors, k, axis=0)
    else:
        colors = MASK_COLORS[np.arange(k) % len(MASK_COLORS)] / 255.0
    colors_t = torch.from_numpy(colors).view(k, 1, 1, 1, 3)

    weights = masks.unsqueeze(-1)  # [K, T, H, W, 1]
    denom = weights.sum(dim=0).clamp(min=1e-6)  # [T, H, W, 1]
    color_mix = (weights * colors_t).sum(dim=0) / denom
    opacity = alpha * masks.max(dim=0).values.unsqueeze(-1)
    return (src * (1.0 - opacity) + color_mix * opacity).clamp(0.0, 1.0)
