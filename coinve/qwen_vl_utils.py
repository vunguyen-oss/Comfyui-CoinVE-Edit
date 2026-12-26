"""Minimal frame/image preprocessing replicating CoinVE-Edit's qwen_vl_utils exactly.

CoinVE-Edit was trained with the bundled DiffSynth qwen_vl_utils defaults:
  - image_patch_size = 14 (hence image_factor = 28)
  - SPATIAL_MERGE_SIZE = 2
  - FPS_MAX_FRAMES = 16
  - FRAME_FACTOR = 2
  - No video_kwargs passed to processor() (do_sample_frames left at processor default)
Preserving these exact helpers keeps (T_v, H_v, W_v) and visual tokens bit-aligned
with the trained Qwen3-VL LoRA and MaskHead.
"""
from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from torchvision.transforms import InterpolationMode

MAX_RATIO = 200
SPATIAL_MERGE_SIZE = 2
IMAGE_MIN_TOKEN_NUM = 4
IMAGE_MAX_TOKEN_NUM = 16384
VIDEO_MIN_TOKEN_NUM = 128
VIDEO_MAX_TOKEN_NUM = 768
FRAME_FACTOR = 2
FPS_MAX_FRAMES = 16
MODEL_SEQ_LEN = 128000


def _round_by_factor(number: float, factor: int) -> int:
    return round(number / factor) * factor


def _ceil_by_factor(number: float, factor: int) -> int:
    return math.ceil(number / factor) * factor


def _floor_by_factor(number: float, factor: int) -> int:
    return math.floor(number / factor) * factor


def smart_resize(
    height: int,
    width: int,
    factor: int,
    min_pixels: int | None = None,
    max_pixels: int | None = None,
) -> tuple[int, int]:
    max_pixels = max_pixels if max_pixels is not None else (IMAGE_MAX_TOKEN_NUM * factor**2)
    min_pixels = min_pixels if min_pixels is not None else (IMAGE_MIN_TOKEN_NUM * factor**2)
    if max(height, width) / max(min(height, width), 1) > MAX_RATIO:
        raise ValueError(f"Aspect ratio exceeds {MAX_RATIO}: {height}x{width}")

    h_bar = max(factor, _round_by_factor(height, factor))
    w_bar = max(factor, _round_by_factor(width, factor))
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = _floor_by_factor(height / beta, factor)
        w_bar = _floor_by_factor(width / beta, factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = _ceil_by_factor(height * beta, factor)
        w_bar = _ceil_by_factor(width * beta, factor)
    return max(factor, h_bar), max(factor, w_bar)


def _to_rgb(pil_image: Image.Image) -> Image.Image:
    if pil_image.mode == "RGBA":
        bg = Image.new("RGB", pil_image.size, (255, 255, 255))
        bg.paste(pil_image, mask=pil_image.split()[3])
        return bg
    return pil_image.convert("RGB")


def _prepare_frame(
    pil_image: Image.Image,
    patch_factor: int,
    min_pixels: int | None = None,
    max_pixels: int | None = None,
) -> Image.Image:
    image = _to_rgb(pil_image)
    width, height = image.size
    eff_min = min_pixels if min_pixels is not None else (IMAGE_MIN_TOKEN_NUM * patch_factor**2)
    eff_max = max_pixels if max_pixels is not None else (IMAGE_MAX_TOKEN_NUM * patch_factor**2)
    rh, rw = smart_resize(height, width, factor=patch_factor, min_pixels=eff_min, max_pixels=eff_max)
    return image.resize((rw, rh))


def process_pil_video_for_coinve(
    frames: list[Image.Image],
    max_pixels_per_frame: int | None = 262144,
    image_patch_size: int = 14,
) -> torch.Tensor:
    """Replicate CoinVE's exact list-of-PIL branch of fetch_video()."""
    if not frames:
        raise ValueError("Source video frame list is empty.")

    image_factor = image_patch_size * SPATIAL_MERGE_SIZE
    video_frame_min_pixels = VIDEO_MIN_TOKEN_NUM * image_factor * image_factor
    video_frame_max_pixels = VIDEO_MAX_TOKEN_NUM * image_factor * image_factor

    if len(frames) > FPS_MAX_FRAMES:
        idx = torch.linspace(0, len(frames) - 1, FPS_MAX_FRAMES).round().long().tolist()
        sampled_frames = [frames[i] for i in idx]
    else:
        sampled_frames = list(frames)

    frame_patch_factor = image_factor * SPATIAL_MERGE_SIZE
    max_workers = min(8, len(sampled_frames))
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [
            executor.submit(
                _prepare_frame,
                frame,
                frame_patch_factor,
                None,
                max_pixels_per_frame,
            )
            for frame in sampled_frames
        ]
        image_list = [f.result() for f in futures]

    video = torch.stack(
        [torch.from_numpy(np.array(img).transpose(2, 0, 1)) for img in image_list]
    )

    nframes, _, height, width = video.shape
    min_pixels = video_frame_min_pixels
    total_pixels = MODEL_SEQ_LEN * image_factor * image_factor * 0.9
    max_pixels = max(min(video_frame_max_pixels, total_pixels / nframes * FRAME_FACTOR), int(min_pixels * 1.05))
    if max_pixels_per_frame is not None:
        max_pixels = min(max_pixels_per_frame, max_pixels)

    resized_h, resized_w = smart_resize(
        height,
        width,
        factor=image_factor,
        min_pixels=min_pixels,
        max_pixels=max_pixels,
    )
    return transforms.functional.resize(
        video,
        [resized_h, resized_w],
        interpolation=InterpolationMode.BICUBIC,
        antialias=True,
    ).float()


def prepare_single_image_for_coinve(
    image: Image.Image,
    image_patch_size: int = 14,
) -> Image.Image:
    patch_factor = int(image_patch_size * SPATIAL_MERGE_SIZE)
    return _prepare_frame(image, patch_factor=patch_factor)
