# ComfyUI-CoinVE-Edit (Pure V3)

ComfyUI V3 custom nodes (`comfy_api.latest`) for [**CoinVE-Edit**](https://github.com/coinve200k/CoinVE-200K) compositional multi-instruction video editing — built on **Wan2.1-T2V-14B** + **Qwen3-VL-8B-Instruct** without requiring DiffSynth, DeepSpeed, FlashAttention-3, or GGUF.

## Features
- **Pure V3 API (`comfy_api.latest`)**: `ComfyExtension`, `async def comfy_entrypoint()`, `io.ComfyNode`, `io.Schema`, `io.Autogrow`.
- **Lazy checkpoint loading**: Reads only the Qwen3-VL + MaskHead subset in `CoinVEQwenVLLoader` and only the DiT LoRA + `vae_condition` + `residual_alpha` subset in `CoinVEApplyModel`.
- **FP8-friendly (no GGUF)**:
  - Works with native ComfyUI **BF16 or FP8** `Wan2.1-T2V-14B` models via `Load Diffusion Model` (`UNETLoader`).
  - `CoinVEQwenVLLoader` supports `fp8_e4m3fn` weight-only storage (merges rank-256 LoRA in FP32 *before* quantizing to FP8; works on Ampere SM86, Ada, Hopper, and Blackwell).
- **Exact CoinVE-Edit parity**:
  - Preserves CoinVE's `qwen_vl_utils` video sampling, `<|object_ref_start|>` learnable query scatter, `MaskHead`, `vae_condition * sigma` residual injection, `text_embedding` bypass, and `replace_delta` / `additive` residual composite cross-attention.
- **No forked `modeling_qwen3_vl.py`**: Injects `learnable_query` embeddings via a scoped `embed_tokens` forward hook compatible with `transformers` 4.57+ and 5.x.

## Required Models
1. **CoinVE-Edit adapter checkpoint** (`coinve_edit_composite_vllm256_dit128.safetensors`, ~2.85 GB):
   - Download from [FireCRT/CoinVE-Edit](https://huggingface.co/FireCRT/CoinVE-Edit)
   - Place in `ComfyUI/models/coinve/` (or `ComfyUI/models/loras/`).
2. **Wan2.1-T2V-14B** (BF16 or FP8 `safetensors`):
   - Place in `ComfyUI/models/diffusion_models/` and load with ComfyUI's `Load Diffusion Model` (`UNETLoader`).
3. **Wan2.1 VAE**:
   - Place in `ComfyUI/models/vae/` and load with `Load VAE`.
4. **Qwen3-VL-8B-Instruct** (~16.3 GiB, all 13 files: 4 `.safetensors` shards + `.json` config/tokenizer/preprocessor files):
   - Download [Qwen/Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) into `ComfyUI/models/LLM/Qwen3-VL-8B-Instruct/` and pass that folder path to `qwen_model_path` in `CoinVEQwenVLLoader` (recommended so it doesn't download into the HuggingFace cache on your system drive).
   - Alternatively, leave `qwen_model_path` as `Qwen/Qwen3-VL-8B-Instruct` to auto-download via HuggingFace Hub.
5. **Optional — for `CoinVEApplyVACE` only**:
   - `Wan2_1-VACE-module-14B_fp8_e4m3fn_scaled_KJ.safetensors` (~2.84 GiB) from [Kijai/WanVideo_comfy_fp8_scaled](https://huggingface.co/Kijai/WanVideo_comfy_fp8_scaled/tree/main/VACE) → `ComfyUI/models/diffusion_models/`
   - `umt5_xxl_fp8_e4m3fn_scaled.safetensors` → `ComfyUI/models/text_encoders/` (recommended for `vace_conditioning`, type `wan`)

## Nodes
1. **`CoinVE Qwen3-VL Loader`**: Loads Qwen3-VL-8B-Instruct, merges rank-256 MLLM LoRA, loads `video_queries`, `connector`, and `MaskHead`.
2. **`CoinVE Edit Regions`** *(optional)*: Single node with 5 `mask_1..mask_5` + `prompt_1..prompt_5` pairs (matches CoinVE-Edit's 2–5 instruction range; blank prompts are skipped). Plug `regions` into `CoinVE Encode` for multi-region edits without relying on `MaskHead`.
3. **`CoinVE Encode Video & Instructions`**: Quantizes input frames to `4k+1` (dims divisible by 32), encodes global + per-instruction contexts using either chained `regions` or `prompts_text` + optional single `mask` (`mask_source`: `prefer_user` / `user_only` / `predicted_only`, skipping `MaskHead` and `sigmoid` for exact `[0, 1]` user masks), encodes source video via Wan VAE, and unloads Qwen3-VL before sampling.
4. **`CoinVE Apply Adapter & Residual Attention`**: Applies DiT rank-128 LoRA via ComfyUI's native `ModelPatcher`, sets `ModelSamplingDiscreteFlow(shift=5.0)`, accepts an optional `mask` override so you can swap masks without re-running Qwen3-VL, offers optional `source_cond_in_mask_scale` (default `1.0` = exact upstream parity; `0.0–0.4` attenuates `vae_condition * sigma` inside the mask union for cleaner removals), and registers the `WrappersMP.DIFFUSION_MODEL` wrapper for `text_embedding` bypass, `vae_condition * sigma` residual, and sparse/in-place residual composite cross-attention.
5. **`CoinVE Extract Instruction Mask`**: Extracts a single instruction's mask (`0..K-1`), colored overlay, and prompt string.
6. **`CoinVE Apply VACE Reference (Experimental)`** *(optional)*: Chain **after** `CoinVE Apply Adapter & Residual Attention` using a `VaceWanModel` (e.g., `Wan2.1-T2V-14B` + `Wan2_1-VACE-module-14B_fp8_e4m3fn_scaled_KJ.safetensors` loaded via KJNodes `DiffusionModelLoaderKJ`). Prepends 1–N `reference_images` as clean VACE slots with optional UMT5 `vace_conditioning` (recommended `vace_strength`: `0.1–0.4`, default `0.3`). Supports optional `use_masked_video_body` (with `image` connected) to keep unmasked pixels in VACE's `inactive` stream while graying out the masked region to `0.5` for removal/inpainting. Wire `latent` → `KSampler`, then **`TrimVideoLatent(trim_amount=trim_latent)`** → `VAEDecode`. Core CoinVE-Edit is unchanged when not connected.

## Recommended Sampler Settings
- **Steps**: `50`
- **CFG**: `1.0` (single conditional pass, matching CoinVE-Edit)
- **Sampler**: `euler`
- **Scheduler**: `simple`
- **Sigma shift**: `5.0` (applied automatically by `CoinVEApplyModel`)

## Hardware Notes
- Upstream H200 benchmark (BF16, no offload, 720p, 49 frames, 50 steps): **53.7 GB VRAM / 279 s**.
- Splitting Qwen3-VL encoding and Wan2.1-14B sampling lets ComfyUI offload Qwen3-VL completely before denoising, making **16–24 GB GPUs** practical with FP8 Wan2.1-14B and FP8 Qwen3-VL.
- On **8 GB GPUs (e.g., RTX 3070 Ti)**, 14B+8B inference even in FP8 relies heavily on system RAM offloading and will be very slow; start with small resolutions (e.g., `max_pixels=262144`) and short clips (`max_frames=9` or `13`).
