"""SD route encoders and the route cross-attentions.

RouteSegmentEncoder: the (P,5) route [x, y, vx, vy, heading] as a sequence of P/5 segment tokens (~5 m each),
the K/V of the route_cross_attn ops (RouteCrossAttention, RouteGatedCrossAttention).
"""
import math
from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as torch_F

from mmengine.model import BaseModule, xavier_init
from mmengine.registry import MODELS


ROUTE_SEG_LEN = 5   # points per K/V token (~5 m at the 1 m route spacing)


class RouteSegmentEncoder(nn.Module):
    """(B,P,5) route + (B,P) mask -> (B,P/5,D) segment tokens + (B,P/5) bool valid.

    Point features are relative to the LINE's first point (one frame for every token); the
    segment-start Fourier term and a learned segment-index embedding carry absolute position
    and order. A segment with no valid point is marked invalid and must be masked as a key.

    Per point: Linear(6,D)-LayerNorm-ReLU-Linear(D,D), then a max-pool over the segment's points.
    """

    def __init__(self, dim: int, num_points: int, num_freq_bands: int = 64):
        super().__init__()
        assert num_points % ROUTE_SEG_LEN == 0, (
            f"route_num_points ({num_points}) must be divisible by {ROUTE_SEG_LEN}")
        self.num_segments = num_points // ROUTE_SEG_LEN
        self.point_mlp = nn.Sequential(nn.Linear(6, dim), nn.LayerNorm(dim),
                                       nn.ReLU(inplace=True), nn.Linear(dim, dim))
        self.seg_pos_emb = FourierEmbedding(3, dim, num_freq_bands)
        self.seg_index_emb = nn.Embedding(self.num_segments, dim)
        self.norm = nn.LayerNorm(dim)

    def forward(self, route: torch.Tensor, route_mask: torch.Tensor):
        B, P, C = route.shape
        S, L = self.num_segments, ROUTE_SEG_LEN
        assert P == S * L and C == 5, f"expected (B,{S * L},5), got {tuple(route.shape)}"
        route_mask = route_mask.bool()

        seg = route.view(B, S, L, 5)
        seg_mask = route_mask.view(B, S, L)
        seg_valid = seg_mask.any(dim=-1)                                             # [B,S]

        pos, vec, ori = seg[..., 0:2], seg[..., 2:4], seg[..., 4]
        origin = pos[:, 0:1, 0:1, :]                                                 # line origin
        feat = torch.cat([pos - origin, vec, ori.cos()[..., None], ori.sin()[..., None]], dim=-1)
        # zero invalid points before the MLP so its bias cannot win the max-pool
        feat = feat * seg_mask[..., None].to(feat.dtype)
        pt = self.point_mlp(feat).masked_fill(~seg_mask[..., None], float("-inf"))
        tok = pt.max(dim=2).values
        tok = torch.where(seg_valid[..., None], tok, torch.zeros_like(tok))         # all -inf -> 0

        seg_start = torch.cat([pos[:, :, 0, :], ori[:, :, 0, None]], dim=-1)         # [B,S,3]
        tok = tok + self.seg_pos_emb(seg_start) * seg_valid[..., None].to(tok.dtype)
        tok = tok + self.seg_index_emb.weight[None]
        return self.norm(tok), seg_valid


@MODELS.register_module()
class RouteCrossAttention(BaseModule):
    """route_cross_attn: queries attend the route segment tokens (no query/key PE), post-norm residual
    (`dropout(out) + identity`; the following 'norm' op normalises).

    A learned always-visible no_route token is prepended to K/V: a sample without a route has an all-False
    mask, and an all-masked softmax row is NaN.
    """

    def __init__(self,
                 embed_dims=256,
                 num_heads=8,
                 dropout=0.1,
                 batch_first=False,
                 norm_cfg=None,
                 init_cfg=None,
                 **kwargs):
        super().__init__(init_cfg)
        if embed_dims % num_heads != 0:
            raise ValueError(f'embed_dims must be divisible by num_heads, '
                             f'but got {embed_dims} and {num_heads}')
        self.embed_dims = embed_dims
        self.num_heads = num_heads
        self.norm_cfg = norm_cfg
        self.batch_first = batch_first
        self.attn_drop = float(dropout)
        self.dropout = nn.Dropout(dropout)
        self.q_proj = nn.Linear(embed_dims, embed_dims)
        self.k_proj = nn.Linear(embed_dims, embed_dims)
        self.v_proj = nn.Linear(embed_dims, embed_dims)
        self.out_proj = nn.Linear(embed_dims, embed_dims)
        self.no_route_token = nn.Parameter(torch.zeros(1, 1, embed_dims))
        self.init_weights()

    def init_weights(self):
        """Default initialization for Parameters of Module."""
        for m in (self.q_proj, self.k_proj, self.v_proj, self.out_proj):
            xavier_init(m, distribution='uniform', bias=0.)
        nn.init.normal_(self.no_route_token, std=0.02)
        self._is_init = True

    def forward(self,
                query,
                key=None,
                value=None,
                identity=None,
                query_pos=None,
                key_padding_mask=None,
                **kwargs):
        # query [Q,B,D]; key/value [S,B,D] route tokens; key_padding_mask [B,S] True = ignore.
        if value is None:
            value = key
        if identity is None:
            identity = query
        if self.batch_first:
            query = query.permute(1, 0, 2)
            key = key.permute(1, 0, 2)
            value = value.permute(1, 0, 2)
        Q, B, D = query.shape
        H = self.num_heads
        dh = D // H

        nrt = self.no_route_token.to(key.dtype).expand(1, B, D)
        key = torch.cat([nrt, key], dim=0)                                           # [1+S,B,D]
        value = torch.cat([nrt, value], dim=0)
        N = key.shape[0]
        keep = torch.ones(B, N, dtype=torch.bool, device=query.device)
        if key_padding_mask is not None:
            keep[:, 1:] = ~key_padding_mask.bool()

        q = self.q_proj(query).view(Q, B, H, dh).permute(1, 2, 0, 3)                # [B,H,Q,dh]
        k = self.k_proj(key).view(N, B, H, dh).permute(1, 2, 0, 3)
        v = self.v_proj(value).view(N, B, H, dh).permute(1, 2, 0, 3)
        out = torch_F.scaled_dot_product_attention(
            q, k, v, attn_mask=keep[:, None, None, :],
            dropout_p=self.attn_drop if self.training else 0.0)                       # [B,H,Q,dh]
        out = self.out_proj(out.permute(2, 0, 1, 3).reshape(Q, B, D))
        if self.batch_first:
            out = out.permute(1, 0, 2)
        return self.dropout(out) + identity


@MODELS.register_module()
class RouteGatedCrossAttention(BaseModule):
    """route_cross_attn: pre-norm cross-attention + its own FFN, each residual through a zero-init gate
    (identity at init). It carries its own norms (no 'norm' op after it in operation_order). Same call
    contract and no_route token as RouteCrossAttention.
    """

    def __init__(self,
                 embed_dims=256,
                 num_heads=8,
                 feedforward_channels=None,
                 dropout=0.0,
                 batch_first=False,
                 init_cfg=None,
                 **kwargs):
        super().__init__(init_cfg)
        self.embed_dims = embed_dims
        self.batch_first = batch_first
        self.attn = nn.MultiheadAttention(embed_dims, num_heads, dropout=dropout, batch_first=True)
        self.no_route_token = nn.Parameter(torch.zeros(1, 1, embed_dims))
        d_ffn = feedforward_channels or 4 * embed_dims
        self.ffn = nn.Sequential(
            nn.Linear(embed_dims, d_ffn), nn.ReLU(inplace=True),
            nn.Dropout(dropout), nn.Linear(d_ffn, embed_dims),
        )
        self.norm_attn = nn.LayerNorm(embed_dims)
        self.norm_ffn = nn.LayerNorm(embed_dims)
        self.dropout = nn.Dropout(dropout)
        self.gate_attn = nn.Linear(embed_dims, embed_dims)
        self.gate_ffn = nn.Linear(embed_dims, embed_dims)
        self.init_weights()

    def init_weights(self):
        """Gates zero (identity at init); no_route_token N(0, 0.02); the rest torch defaults."""
        nn.init.normal_(self.no_route_token, std=0.02)
        for g in (self.gate_attn, self.gate_ffn):
            nn.init.zeros_(g.weight)
            nn.init.zeros_(g.bias)
        self._is_init = True

    def forward(self, query, key=None, value=None, identity=None, query_pos=None,
                key_padding_mask=None, **kwargs):
        # query [Q,B,D]; key [S,B,D] route tokens (value == key); key_padding_mask [B,S] True = ignore.
        if not self.batch_first:
            query, key = query.permute(1, 0, 2), key.permute(1, 0, 2)
        B = query.shape[0]
        kv = torch.cat([self.no_route_token.to(key.dtype).expand(B, -1, -1), key], dim=1)  # [B,1+S,D]
        pad = torch.zeros(B, kv.shape[1], dtype=torch.bool, device=query.device)
        if key_padding_mask is not None:
            pad[:, 1:] = key_padding_mask.bool()
        attn_out, _ = self.attn(self.norm_attn(query), kv, kv, key_padding_mask=pad, need_weights=False)
        query = query + self.dropout(self.gate_attn(attn_out))
        query = query + self.dropout(self.gate_ffn(self.ffn(self.norm_ffn(query))))
        if not self.batch_first:
            query = query.permute(1, 0, 2)
        return query


class FourierEmbedding(nn.Module):
    """PLUTO FourierEmbedding over continuous inputs (per-dim frequency bands + MLP)."""

    def __init__(self, input_dim: int, hidden_dim: int, num_freq_bands: int) -> None:
        super(FourierEmbedding, self).__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim

        self.freqs = nn.Embedding(input_dim, num_freq_bands) if input_dim != 0 else None
        self.mlps = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(num_freq_bands * 2 + 1, hidden_dim),
                    nn.LayerNorm(hidden_dim),
                    nn.ReLU(inplace=True),
                    nn.Linear(hidden_dim, hidden_dim),
                )
                for _ in range(input_dim)
            ]
        )
        self.to_out = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, continuous_inputs: Optional[torch.Tensor]) -> torch.Tensor:
        x = continuous_inputs.unsqueeze(-1) * self.freqs.weight * 2 * math.pi
        x = torch.cat([x.cos(), x.sin(), continuous_inputs.unsqueeze(-1)], dim=-1)
        continuous_embs: List[Optional[torch.Tensor]] = [None] * self.input_dim
        for i in range(self.input_dim):
            continuous_embs[i] = self.mlps[i](x[..., i, :])
        x = torch.stack(continuous_embs).sum(dim=0)
        return self.to_out(x)
