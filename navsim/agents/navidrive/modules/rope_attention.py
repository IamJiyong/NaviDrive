"""Path-pooled RoPE attentions of the SWNet decoders (IntentExpert and Safety Guardrail).

RoPEGlobalCrossAttention: global_cross_attn, trajectory queries attend the BEV patch K/V
(k: 2D axial RoPE at the patch centers; q: RoPE pooled over the query's waypoints).
RoPETrajSelfAttention: self_attn among the trajectory queries, path-pooled RoPE on q and k.
Neither applies an additive positional encoding.
"""
import torch
import torch.nn as nn
import torch.nn.functional as torch_F

from mmengine.model import BaseModule, constant_init, xavier_init
from mmengine.registry import MODELS


@MODELS.register_module()
class RoPEGlobalCrossAttention(BaseModule):
    """global_cross_attn with 2D axial RoPE in metres (rope_xy_span = grid_config x / y spans).

    k: RoPE at the patch-center coords. q (a trajectory, not a point): path-pooled
    RoPE q' = sum_t w_t * RoPE(q, waypoint_t), w = softmax(Linear(q)) (zero-init -> uniform),
    computed per freq pair as q' = q*C + rotate(q)*S with C/S = sum_t w_t cos/sin(freq*coord_t).
    Dropout as in mmcv MultiheadAttention: attention dropout + output dropout before the identity add."""

    def __init__(self,
                 embed_dims=256,
                 num_heads=8,
                 dropout=0.1,
                 batch_first=False,
                 norm_cfg=None,
                 init_cfg=None,
                 num_pose=9,
                 rope_theta=100.0,
                 rope_xy_span=(64.0, 64.0),
                 **kwargs):
        super().__init__(init_cfg)
        if embed_dims % num_heads != 0:
            raise ValueError(f'embed_dims must be divisible by num_heads, '
                             f'but got {embed_dims} and {num_heads}')
        dim_per_head = embed_dims // num_heads
        assert dim_per_head % 4 == 0, (
            f"RoPE needs head_dim divisible by 4 (x/y axial freq pairs), got {dim_per_head}")
        self.embed_dims = embed_dims
        self.num_heads = num_heads
        self.num_pose = num_pose
        self.norm_cfg = norm_cfg
        self.batch_first = batch_first
        self.attn_drop = float(dropout)
        self.dropout = nn.Dropout(dropout)
        self.q_proj = nn.Linear(embed_dims, embed_dims)
        self.k_proj = nn.Linear(embed_dims, embed_dims)
        self.v_proj = nn.Linear(embed_dims, embed_dims)
        self.out_proj = nn.Linear(embed_dims, embed_dims)
        self.w_linear = nn.Linear(embed_dims, num_pose)
        n_pairs = dim_per_head // 4
        freqs = float(rope_theta) ** (-torch.arange(n_pairs, dtype=torch.float32) / n_pairs)
        self.register_buffer("freqs", freqs, persistent=False)
        self.register_buffer("xy_span", torch.tensor(rope_xy_span, dtype=torch.float32),
                             persistent=False)
        self.init_weights()

    def init_weights(self):
        """Default initialization for Parameters of Module."""
        for m in (self.q_proj, self.k_proj, self.v_proj, self.out_proj):
            xavier_init(m, distribution='uniform', bias=0.)
        constant_init(self.w_linear, val=0., bias=0.)  # zero-init -> exactly uniform w at start
        self._is_init = True

    @staticmethod
    def _rot(x, cos, sin):
        # x [..., F, 2] freq pairs; per-pair phase cos/sin broadcast over [..., F]
        a, b = x[..., 0], x[..., 1]
        return torch.stack([a * cos - b * sin, a * sin + b * cos], dim=-1)

    def forward(self,
                query,
                key=None,
                value=None,
                identity=None,
                query_pos=None,
                q_pts_norm=None,
                k_xy_norm=None,
                q_pts_multi=None,
                q_pts_mode_w=None,
                kv_groups=1,
                **kwargs):
        # query [K,B,D]; key/value [N,B,D]; q_pts_norm [B,K,P,2] / k_xy_norm [N,2] normalized
        # (dim0 = x/forward, dim1 = y/lateral), scaled to metres by xy_span. query_pos is unused.
        # q_pts_multi [B,n_rep,M,P,2] + q_pts_mode_w [B,n_rep,M]: the first n_rep query tokens take
        # the mode-weighted cos/sin over their M mode paths (as in RoPETrajSelfAttention).
        # kv_groups G > 1: the query batch is G groups folded as g*Bk+b over a key/value batch Bk;
        # k/v are projected and rotated once and the groups are folded into the query length
        # (same result as repeating key/value G times).
        if key is None:
            key = query
        if value is None:
            value = key
        if identity is None:
            identity = query
        if self.batch_first:
            assert kv_groups == 1, "kv_groups > 1 is only supported with batch_first=False"
            query = query.permute(1, 0, 2)
            key = key.permute(1, 0, 2)
            value = value.permute(1, 0, 2)
        Kq, B, D = query.shape
        N, Bk = key.shape[0], key.shape[1]
        assert B == kv_groups * Bk, (
            f"query batch {B} must equal kv_groups {kv_groups} x key batch {Bk}")
        H, nf = self.num_heads, self.freqs.shape[0]
        dh = D // H

        w = self.w_linear(query).permute(1, 0, 2).softmax(-1)                        # [B,K,P]
        ang_q = (q_pts_norm.to(torch.float32) * self.xy_span).unsqueeze(-1) * self.freqs  # [B,K,P,2,nf]
        Cq = (ang_q.cos() * w[..., None, None]).sum(dim=2)                           # [B,K,2,nf]
        Sq = (ang_q.sin() * w[..., None, None]).sum(dim=2)
        if q_pts_multi is not None:
            # first n_rep queries: mode-weighted cos/sin, then waypoint pooling
            n_rep = q_pts_multi.shape[1]
            wp = w[:, :n_rep]                                                        # [B,n_rep,P]
            angm = (q_pts_multi.to(torch.float32) * self.xy_span).unsqueeze(-1) * self.freqs  # [B,n_rep,M,P,2,nf]
            mw = q_pts_mode_w[..., None, None, None]                                 # [B,n_rep,M,1,1,1]
            cos_m = (angm.cos() * mw).sum(dim=2)                                     # [B,n_rep,P,2,nf]
            sin_m = (angm.sin() * mw).sum(dim=2)
            Cq = torch.cat([(cos_m * wp[..., None, None]).sum(dim=2), Cq[:, n_rep:]], dim=1)  # [B,K,2,nf]
            Sq = torch.cat([(sin_m * wp[..., None, None]).sum(dim=2), Sq[:, n_rep:]], dim=1)
        ang_k = (k_xy_norm.to(torch.float32) * self.xy_span).unsqueeze(-1) * self.freqs   # [N,2,nf]
        Ck, Sk = ang_k.cos(), ang_k.sin()

        q = self.q_proj(query).view(Kq, B, H, dh).permute(1, 2, 0, 3)                # [B,H,K,dh]
        k = self.k_proj(key).view(N, Bk, H, dh).permute(1, 2, 0, 3)                  # [Bk,H,N,dh]
        v = self.v_proj(value).view(N, Bk, H, dh).permute(1, 2, 0, 3)
        # head_dim layout: [x-half | y-half], each half = nf (a,b) pairs; rotate in fp32
        qr = self._rot(q.reshape(B, H, Kq, 2, nf, 2).float(), Cq[:, None], Sq[:, None])
        kr = self._rot(k.reshape(Bk, H, N, 2, nf, 2).float(), Ck[None, None], Sk[None, None])
        q = qr.reshape(B, H, Kq, dh).to(v.dtype)
        k = kr.reshape(Bk, H, N, dh).to(v.dtype)
        G = kv_groups
        if G > 1:
            q = q.view(G, Bk, H, Kq, dh).permute(1, 2, 0, 3, 4).reshape(Bk, H, G * Kq, dh)

        out = torch_F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.attn_drop if self.training else 0.0)             # [Bk,H,G*K,dh]
        if G > 1:
            out = out.view(Bk, H, G, Kq, dh).permute(2, 0, 1, 3, 4).reshape(B, H, Kq, dh)
        out = out.permute(2, 0, 1, 3).reshape(Kq, B, D)
        out = self.out_proj(out)
        if self.batch_first:
            out = out.permute(1, 0, 2)
        return self.dropout(out) + identity


@MODELS.register_module()
class RoPETrajSelfAttention(BaseModule):
    """self_attn among the trajectory queries with path-pooled 2D axial RoPE on both q and k.
    Each token pools its own waypoint phases: C/S = sum_t w_t cos/sin(freq*coord_t) with
    w = softmax(Linear(q)) (zero-init -> uniform), one distribution per token shared by its q and k.
    Dropout as in mmcv MultiheadAttention."""

    def __init__(self,
                 embed_dims=256,
                 num_heads=8,
                 dropout=0.1,
                 batch_first=False,
                 norm_cfg=None,
                 init_cfg=None,
                 num_pose=9,
                 rope_theta=100.0,
                 rope_xy_span=(64.0, 64.0),
                 **kwargs):
        super().__init__(init_cfg)
        if embed_dims % num_heads != 0:
            raise ValueError(f'embed_dims must be divisible by num_heads, '
                             f'but got {embed_dims} and {num_heads}')
        dim_per_head = embed_dims // num_heads
        assert dim_per_head % 4 == 0, (
            f"RoPE needs head_dim divisible by 4 (x/y axial freq pairs), got {dim_per_head}")
        self.embed_dims = embed_dims
        self.num_heads = num_heads
        self.num_pose = num_pose
        self.norm_cfg = norm_cfg
        self.batch_first = batch_first
        self.attn_drop = float(dropout)
        self.dropout = nn.Dropout(dropout)
        self.q_proj = nn.Linear(embed_dims, embed_dims)
        self.k_proj = nn.Linear(embed_dims, embed_dims)
        self.v_proj = nn.Linear(embed_dims, embed_dims)
        self.out_proj = nn.Linear(embed_dims, embed_dims)
        self.w_linear = nn.Linear(embed_dims, num_pose)
        n_pairs = dim_per_head // 4
        freqs = float(rope_theta) ** (-torch.arange(n_pairs, dtype=torch.float32) / n_pairs)
        self.register_buffer("freqs", freqs, persistent=False)
        self.register_buffer("xy_span", torch.tensor(rope_xy_span, dtype=torch.float32),
                             persistent=False)
        self.init_weights()

    def init_weights(self):
        """Default initialization for Parameters of Module."""
        for m in (self.q_proj, self.k_proj, self.v_proj, self.out_proj):
            xavier_init(m, distribution='uniform', bias=0.)
        constant_init(self.w_linear, val=0., bias=0.)  # zero-init -> exactly uniform w at start
        self._is_init = True

    @staticmethod
    def _rot(x, cos, sin):
        # x [..., F, 2] freq pairs; per-pair phase cos/sin broadcast over [..., F]
        a, b = x[..., 0], x[..., 1]
        return torch.stack([a * cos - b * sin, a * sin + b * cos], dim=-1)

    def forward(self,
                query,
                key=None,
                value=None,
                identity=None,
                query_pos=None,
                q_pts_norm=None,
                q_pts_multi=None,
                q_pts_mode_w=None,
                **kwargs):
        # query [K,B,D]; q_pts_norm [B,K,P,2] normalized (dim0 = x/forward, dim1 = y/lateral),
        # scaled to metres by xy_span. query_pos is unused.
        # q_pts_multi [B,n_rep,M,P,2] + q_pts_mode_w [B,n_rep,M]: the first n_rep tokens (agent
        # tokens, which carry M mode paths) take the mode-weighted average of the cos/sin PHASES
        # (not of the coordinates), then pool over waypoints. The other tokens use q_pts_norm.
        if key is None:
            key = query
        if value is None:
            value = key
        if identity is None:
            identity = query
        if self.batch_first:
            query = query.permute(1, 0, 2)
            key = key.permute(1, 0, 2)
            value = value.permute(1, 0, 2)
        Kq, B, D = query.shape
        H, nf = self.num_heads, self.freqs.shape[0]
        dh = D // H

        w = self.w_linear(query).permute(1, 0, 2).softmax(-1)                        # [B,Kq,P] path-pool wts
        ang = (q_pts_norm.to(torch.float32) * self.xy_span).unsqueeze(-1) * self.freqs    # [B,Kq,P,2,nf]
        C = (ang.cos() * w[..., None, None]).sum(dim=2)                              # [B,Kq,2,nf]
        S = (ang.sin() * w[..., None, None]).sum(dim=2)
        if q_pts_multi is not None:
            # C = sum_p w_pool * [sum_m w_mode * cos(freq * coord_mp)], same for S
            n_rep = q_pts_multi.shape[1]
            wp = w[:, :n_rep]                                                        # [B,n_rep,P]
            angm = (q_pts_multi.to(torch.float32) * self.xy_span).unsqueeze(-1) * self.freqs  # [B,n_rep,M,P,2,nf]
            mw = q_pts_mode_w[..., None, None, None]                                 # [B,n_rep,M,1,1,1]
            cos_m = (angm.cos() * mw).sum(dim=2)                                     # [B,n_rep,P,2,nf]
            sin_m = (angm.sin() * mw).sum(dim=2)
            C = torch.cat([(cos_m * wp[..., None, None]).sum(dim=2), C[:, n_rep:]], dim=1)   # [B,Kq,2,nf]
            S = torch.cat([(sin_m * wp[..., None, None]).sum(dim=2), S[:, n_rep:]], dim=1)

        q = self.q_proj(query).view(Kq, B, H, dh).permute(1, 2, 0, 3)                # [B,H,K,dh]
        k = self.k_proj(key).view(Kq, B, H, dh).permute(1, 2, 0, 3)
        v = self.v_proj(value).view(Kq, B, H, dh).permute(1, 2, 0, 3)
        # head_dim layout: [x-half | y-half], each half = nf (a,b) pairs; rotate in fp32
        q = self._rot(q.reshape(B, H, Kq, 2, nf, 2).float(), C[:, None], S[:, None]).reshape(B, H, Kq, dh).to(v.dtype)
        k = self._rot(k.reshape(B, H, Kq, 2, nf, 2).float(), C[:, None], S[:, None]).reshape(B, H, Kq, dh).to(v.dtype)

        out = torch_F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.attn_drop if self.training else 0.0)             # [B,H,K,dh]
        out = out.permute(2, 0, 1, 3).reshape(Kq, B, D)
        out = self.out_proj(out)
        if self.batch_first:
            out = out.permute(1, 0, 2)
        return self.dropout(out) + identity

