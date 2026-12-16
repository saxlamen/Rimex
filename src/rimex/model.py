"""Compact ~17M-parameter Traditional Chinese Causal Transformer with KV cache."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

KVCache = list[tuple[torch.Tensor, torch.Tensor]]


@dataclass
class RimexConfig:
    vocab_size: int = 7178
    d_model: int = 384
    n_layers: int = 8
    n_heads: int = 6
    n_kv_heads: Optional[int] = None
    ffn_dim: int = 1024
    max_seq_len: int = 256
    dropout: float = 0.05
    rope_theta: float = 10000.0
    norm_eps: float = 1e-6

    def __post_init__(self) -> None:
        if self.n_kv_heads is None:
            self.n_kv_heads = self.n_heads

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "RimexConfig":
        cfg_data = dict(data)
        cfg_data.setdefault("n_kv_heads", cfg_data.get("n_heads"))
        return cls(**cfg_data)


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (computed in float32 for BF16 stability)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_fp32 = x.float()
        rms = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_fp32 * rms).to(x.dtype) * self.weight


def _apply_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Apply rotary positional embeddings to ``x`` of shape ``[B, H, T, D]``."""
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    rotated = torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1)
    return rotated


class CausalSelfAttention(nn.Module):
    """Multi-head / grouped-query causal self-attention with RoPE and optional KV cache."""

    def __init__(self, cfg: RimexConfig) -> None:
        super().__init__()
        if cfg.d_model % cfg.n_heads != 0:
            raise ValueError(f"d_model ({cfg.d_model}) must be divisible by n_heads ({cfg.n_heads})")
        kv_heads = cfg.n_kv_heads if cfg.n_kv_heads is not None else cfg.n_heads
        if cfg.n_heads % kv_heads != 0:
            raise ValueError(f"n_heads ({cfg.n_heads}) must be divisible by n_kv_heads ({kv_heads})")
        self.n_heads = cfg.n_heads
        self.n_kv_heads = kv_heads
        self.n_rep = cfg.n_heads // kv_heads
        self.head_dim = cfg.head_dim
        self.dropout = cfg.dropout

        self.wq = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.wk = nn.Linear(cfg.d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(cfg.d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        past_kv: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, Optional[tuple[torch.Tensor, torch.Tensor]]]:
        bsz, seq_len, _ = x.shape
        q = self.wq(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)

        if past_kv is not None:
            past_k, past_v = past_kv
            k = torch.cat((past_k, k), dim=2)
            v = torch.cat((past_v, v), dim=2)

        new_kv = (k, v) if use_cache else None
        k_attn = k.repeat_interleave(self.n_rep, dim=1) if self.n_rep > 1 else k
        v_attn = v.repeat_interleave(self.n_rep, dim=1) if self.n_rep > 1 else v
        drop_p = self.dropout if self.training else 0.0

        if past_kv is None:
            out = F.scaled_dot_product_attention(q, k_attn, v_attn, dropout_p=drop_p, is_causal=True)
        elif seq_len == 1:
            out = F.scaled_dot_product_attention(q, k_attn, v_attn, dropout_p=drop_p, is_causal=False)
        else:
            past_len = k.shape[2] - seq_len
            attn_mask = torch.ones(
                seq_len,
                past_len + seq_len,
                dtype=torch.bool,
                device=q.device,
            ).tril(diagonal=past_len)
            out = F.scaled_dot_product_attention(
                q, k_attn, v_attn, attn_mask=attn_mask, dropout_p=drop_p, is_causal=False
            )

        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, self.n_heads * self.head_dim)
        return self.wo(out), new_kv


class SwiGLU(nn.Module):
    """Bias-free SwiGLU feed-forward network."""

    def __init__(self, cfg: RimexConfig) -> None:
        super().__init__()
        self.w_gate = nn.Linear(cfg.d_model, cfg.ffn_dim, bias=False)
        self.w_up = nn.Linear(cfg.d_model, cfg.ffn_dim, bias=False)
        self.w_down = nn.Linear(cfg.ffn_dim, cfg.d_model, bias=False)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.w_down(F.silu(self.w_gate(x)) * self.w_up(x)))


class TransformerBlock(nn.Module):
    """Pre-norm Causal Transformer block with RMSNorm, RoPE attention, and SwiGLU."""

    def __init__(self, cfg: RimexConfig) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.attn = CausalSelfAttention(cfg)
        self.ffn_norm = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.ffn = SwiGLU(cfg)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        past_kv: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, Optional[tuple[torch.Tensor, torch.Tensor]]]:
        attn_out, new_kv = self.attn(
            self.attn_norm(x),
            cos=cos,
            sin=sin,
            past_kv=past_kv,
            use_cache=use_cache,
        )
        x = x + attn_out
        x = x + self.ffn(self.ffn_norm(x))
        return x, new_kv


class RimexLM(nn.Module):
    """Compact ~17M Traditional Chinese Causal LM with tied embeddings and KV cache."""

    def __init__(self, cfg: RimexConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.emb_drop = nn.Dropout(cfg.dropout)
        self.layers = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layers)])
        self.norm = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        # Tie input embedding and output projection weights.
        self.lm_head.weight = self.tok_emb.weight

        cos_cached, sin_cached = self._build_rope_cache(cfg.max_seq_len, cfg.head_dim, cfg.rope_theta)
        self.register_buffer("cos_cached", cos_cached, persistent=False)
        self.register_buffer("sin_cached", sin_cached, persistent=False)

        self._init_weights()

    @staticmethod
    def _build_rope_cache(
        max_seq_len: int, head_dim: int, theta: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        positions = torch.arange(max_seq_len, dtype=torch.float32)
        freqs = torch.outer(positions, inv_freq)  # [max_seq_len, head_dim // 2]
        return freqs.cos(), freqs.sin()

    def _init_weights(self) -> None:
        resid_std = 0.02 / math.sqrt(2 * self.cfg.n_layers)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
        for block in self.layers:
            nn.init.normal_(block.attn.wo.weight, mean=0.0, std=resid_std)
            nn.init.normal_(block.ffn.w_down.weight, mean=0.0, std=resid_std)

    def num_parameters(self, unique_only: bool = True) -> int:
        if unique_only:
            seen: set[int] = set()
            total = 0
            for p in self.parameters():
                if p.data_ptr() not in seen:
                    seen.add(p.data_ptr())
                    total += p.numel()
            return total
        return sum(p.numel() for p in self.parameters())

    def forward(
        self,
        input_ids: torch.Tensor,
        kv_cache: Optional[KVCache] = None,
        start_pos: Optional[int] = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, Optional[KVCache]]:
        _, seq_len = input_ids.shape
        if start_pos is None:
            start_pos = kv_cache[0][0].shape[2] if kv_cache is not None else 0

        if start_pos + seq_len > self.cfg.max_seq_len:
            raise ValueError(
                f"Sequence position {start_pos + seq_len} exceeds max_seq_len ({self.cfg.max_seq_len})"
            )

        x = self.emb_drop(self.tok_emb(input_ids))
        cos = self.cos_cached[start_pos : start_pos + seq_len].to(x.dtype).unsqueeze(0).unsqueeze(0)
        sin = self.sin_cached[start_pos : start_pos + seq_len].to(x.dtype).unsqueeze(0).unsqueeze(0)

        new_cache: Optional[KVCache] = [] if use_cache else None
        for idx, layer in enumerate(self.layers):
            past_kv = kv_cache[idx] if kv_cache is not None else None
            x, layer_kv = layer(x, cos=cos, sin=sin, past_kv=past_kv, use_cache=use_cache)
            if use_cache and new_cache is not None and layer_kv is not None:
                new_cache.append(layer_kv)

        logits = self.lm_head(self.norm(x))
        return logits, new_cache
