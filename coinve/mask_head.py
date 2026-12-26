"""MaskHead architecture and mask postprocessing matching CoinVE-Edit exactly."""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadAttention(nn.Module):
    """Standard multi-head attention matching CoinVE-Edit MaskHead."""

    def __init__(self, dim: int, num_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim {dim} must divide num_heads {num_heads}")
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.o_proj = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        b, lq, _ = q.shape
        lk = k.shape[1]
        q = self.q_proj(q).view(b, lq, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(k).view(b, lk, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(v).view(b, lk, self.num_heads, self.head_dim).transpose(1, 2)
        attn = (torch.matmul(q, k.transpose(-1, -2)) * self.scale).softmax(dim=-1)
        attn = self.drop(attn)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(b, lq, self.dim)
        return self.o_proj(out)


class FFN(nn.Module):
    def __init__(self, dim: int, mult: int = 4, dropout: float = 0.0) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim * mult),
            nn.GELU(),
            nn.Linear(dim * mult, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TwoWayBlock(nn.Module):
    """SAM-style two-way attention block (query <-> vision+prompt)."""

    def __init__(self, dim: int, num_heads: int = 8, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm_q1 = nn.LayerNorm(dim)
        self.self_attn = MultiHeadAttention(dim, num_heads, dropout)

        self.norm_q2 = nn.LayerNorm(dim)
        self.norm_v_kv1 = nn.LayerNorm(dim)
        self.q_to_v = MultiHeadAttention(dim, num_heads, dropout)

        self.norm_v1 = nn.LayerNorm(dim)
        self.norm_q_kv1 = nn.LayerNorm(dim)
        self.v_to_q = MultiHeadAttention(dim, num_heads, dropout)

        self.norm_q3 = nn.LayerNorm(dim)
        self.q_ffn = FFN(dim, mult=4, dropout=dropout)

        self.norm_v2 = nn.LayerNorm(dim)
        self.v_ffn = FFN(dim, mult=4, dropout=dropout)

    def forward(self, q: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        nq1 = self.norm_q1(q)
        q = q + self.self_attn(nq1, nq1, nq1)
        nv_kv = self.norm_v_kv1(v)
        q = q + self.q_to_v(self.norm_q2(q), nv_kv, nv_kv)
        nq_kv = self.norm_q_kv1(q)
        v = v + self.v_to_q(self.norm_v1(v), nq_kv, nq_kv)
        q = q + self.q_ffn(self.norm_q3(q))
        v = v + self.v_ffn(self.norm_v2(v))
        return q, v


class MaskHead(nn.Module):
    """Lightweight transformer head predicting [B, T_v, H_v, W_v] edit-region logits."""

    def __init__(
        self,
        vlm_dim: int = 4096,
        hidden: int = 256,
        num_layers: int = 2,
        num_heads: int = 8,
        num_query: int = 4,
        mask_token_index: int = 0,
        dropout: float = 0.0,
        use_grid_pe: bool = True,
        max_t_v: int = 64,
        max_h_v: int = 64,
        max_w_v: int = 64,
        use_prompt_ctx: bool = True,
        ctx_dim: int = 5120,
    ) -> None:
        super().__init__()
        self.vlm_dim = vlm_dim
        self.hidden = hidden
        self.num_query = num_query
        self.mask_token_index = mask_token_index
        self.use_grid_pe = use_grid_pe
        self.use_prompt_ctx = use_prompt_ctx
        self.ctx_dim = ctx_dim

        self.proj_v = nn.Linear(vlm_dim, hidden)
        self.norm_v_in = nn.LayerNorm(hidden)
        self.query_embed = nn.Parameter(torch.zeros(num_query, hidden))
        nn.init.normal_(self.query_embed, std=0.02)

        if use_grid_pe:
            self.pe_t = nn.Parameter(torch.zeros(max_t_v, hidden))
            self.pe_h = nn.Parameter(torch.zeros(max_h_v, hidden))
            self.pe_w = nn.Parameter(torch.zeros(max_w_v, hidden))
            nn.init.normal_(self.pe_t, std=0.02)
            nn.init.normal_(self.pe_h, std=0.02)
            nn.init.normal_(self.pe_w, std=0.02)
            self.max_t_v, self.max_h_v, self.max_w_v = max_t_v, max_h_v, max_w_v

        if use_prompt_ctx:
            self.proj_c = nn.Linear(ctx_dim, hidden)
            self.norm_c_in = nn.LayerNorm(hidden)
            self.type_emb_visual = nn.Parameter(torch.zeros(hidden))
            self.type_emb_prompt = nn.Parameter(torch.zeros(hidden))
            nn.init.normal_(self.type_emb_visual, std=0.02)
            nn.init.normal_(self.type_emb_prompt, std=0.02)

        self.blocks = nn.ModuleList(
            [TwoWayBlock(hidden, num_heads=num_heads, dropout=dropout) for _ in range(num_layers)]
        )
        self.norm_q_final = nn.LayerNorm(hidden)
        self.norm_v_final = nn.LayerNorm(hidden)
        self.final_q_to_v = MultiHeadAttention(hidden, num_heads, dropout)
        self.mask_mlp = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
        )

    def _add_grid_pe(self, v: torch.Tensor, t_v: int, h_v: int, w_v: int) -> torch.Tensor:
        if not self.use_grid_pe:
            return v
        if t_v > self.max_t_v or h_v > self.max_h_v or w_v > self.max_w_v:
            raise ValueError(
                f"Grid {t_v}x{h_v}x{w_v} exceeds MaskHead PE capacity "
                f"({self.max_t_v}x{self.max_h_v}x{self.max_w_v})."
            )
        pe = (
            self.pe_t[:t_v, None, None, :]
            + self.pe_h[None, :h_v, None, :]
            + self.pe_w[None, None, :w_v, :]
        ).reshape(1, t_v * h_v * w_v, -1)
        return v + pe

    def forward(
        self,
        visual_tokens: torch.Tensor,
        t_v: int,
        h_v: int,
        w_v: int,
        ctx_features: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        b, n_v, d = visual_tokens.shape
        if n_v != t_v * h_v * w_v:
            raise ValueError(f"N_v={n_v} != T_v*H_v*W_v={t_v * h_v * w_v}")
        if d != self.vlm_dim:
            raise ValueError(f"visual dim {d} != configured vlm_dim {self.vlm_dim}")

        v = self._add_grid_pe(self.norm_v_in(self.proj_v(visual_tokens)), t_v, h_v, w_v)

        if self.use_prompt_ctx:
            if ctx_features is None:
                raise ValueError("MaskHead has use_prompt_ctx=True but ctx_features is None.")
            if ctx_features.shape[0] != b or ctx_features.shape[-1] != self.ctx_dim:
                raise ValueError(
                    f"ctx_features shape {tuple(ctx_features.shape)} incompatible with "
                    f"batch={b}, ctx_dim={self.ctx_dim}"
                )
            c = self.norm_c_in(self.proj_c(ctx_features))
            v = torch.cat([v + self.type_emb_visual, c + self.type_emb_prompt], dim=1)

        q = self.query_embed.unsqueeze(0).expand(b, -1, -1).contiguous()
        for blk in self.blocks:
            q, v = blk(q, v)

        nv_final = self.norm_v_final(v)
        q = q + self.final_q_to_v(self.norm_q_final(q), nv_final, nv_final)
        mask_token = self.mask_mlp(q[:, self.mask_token_index])
        v_visual = v[:, :n_v, :] if self.use_prompt_ctx else v
        logits = torch.einsum("bd,bnd->bn", mask_token, v_visual)
        return logits.view(b, t_v, h_v, w_v)


def postprocess_mask(
    logits: torch.Tensor,
    mode: str = "sigmoid",
    threshold: float = 0.5,
    floor: float = 0.0,
    dilate_px: int = 0,
    is_probs: bool = False,
) -> torch.Tensor:
    """Postprocess raw MaskHead logits or [0, 1] user masks [B, T, H, W] -> [0, 1]."""
    raw = logits.float()
    if mode == "sigmoid":
        m = raw if is_probs else raw.sigmoid()
    elif mode == "binary":
        probs = raw if is_probs else raw.sigmoid()
        m = (probs > threshold).float()
    elif mode == "none":
        m = raw
    else:
        raise ValueError(f"Unknown mask_postprocess mode: {mode!r}")

    if dilate_px > 0:
        b, t_v, h_v, w_v = m.shape
        k = 2 * dilate_px + 1
        flat = m.reshape(b * t_v, 1, h_v, w_v)
        flat = F.max_pool2d(flat, kernel_size=k, stride=1, padding=dilate_px)
        m = flat.reshape(b, t_v, h_v, w_v)

    if floor > 0:
        return m.clamp(min=floor, max=1.0)
    return m.clamp(min=0.0, max=1.0)


def process_mask_entries_to_grid(
    mask_entries: list[dict],
    target_thw: tuple[int, int, int],
    *,
    mode: str = "sigmoid",
    threshold: float = 0.5,
    floor: float = 0.0,
    dilate_px: int = 0,
    interpolate_mode: str = "trilinear",
) -> torch.Tensor:
    """Postprocess mixed user-prob / predicted-logit mask entries and resample to target_thw."""
    resampled: list[torch.Tensor] = []
    for entry in mask_entries:
        data = entry["data"]  # [T_i, H_i, W_i]
        is_probs = bool(entry.get("is_probs", False))
        proc = postprocess_mask(
            data.unsqueeze(0),
            mode=mode,
            threshold=threshold,
            floor=floor,
            dilate_px=dilate_px,
            is_probs=is_probs,
        )  # [1, T_i, H_i, W_i]
        if tuple(proc.shape[1:]) != target_thw:
            x = proc.unsqueeze(1)  # [1, 1, T_i, H_i, W_i]
            kwargs = {"size": target_thw, "mode": interpolate_mode}
            if interpolate_mode == "trilinear":
                kwargs["align_corners"] = False
            proc = F.interpolate(x, **kwargs).squeeze(1)
        resampled.append(proc[0].clamp(0.0, 1.0))
    return torch.stack(resampled, dim=0)  # [K, T, H, W]


def resample_mask_to_latent_grid(
    mask_pg: torch.Tensor,
    latent_thw: tuple[int, int, int],
    mode: str = "trilinear",
) -> torch.Tensor:
    """Resample patch-grid mask [K, T_v, H_v, W_v] -> DiT latent grid [K, T_l, H_l, W_l]."""
    squeeze_k = mask_pg.ndim == 3
    if squeeze_k:
        mask_pg = mask_pg.unsqueeze(0)
    x = mask_pg.unsqueeze(1).float()
    kwargs = {"size": latent_thw, "mode": mode}
    if mode == "trilinear":
        kwargs["align_corners"] = False
    y = F.interpolate(x, **kwargs).squeeze(1)
    return y.squeeze(0) if squeeze_k else y
