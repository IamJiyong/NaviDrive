"""Scene Encoder temporal fusion (paper Sec. 3.2): RoPE space-time attention over BEV scene tokens.

The current 1 m BEV is patchified into 4 m tokens. The past 1 m BEVs are warped into the current ego frame before they
are tokenized with the same tokenizer (warping 4 m tokens would smear them). Each block runs per-frame spatial
attention, then local (W x W) attention across all frames with 3D axial RoPE on (grid x, grid y, frame); there is no
additive positional encoding.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from typing import Optional

from navsim.agents.navidrive.modules.status_encoder import StatusAttentionEncoder


class _PixelShuffleSceneDecoder(nn.Module):
    def __init__(self, dim: int, out_dim: int, scale: int):
        super().__init__()
        if scale != 4:
            raise ValueError("pixelshuffle scene-token decoder currently expects patch_size=4")
        self.net = nn.Sequential(
            nn.Conv2d(dim, dim * 4, kernel_size=3, padding=1),
            nn.PixelShuffle(2),
            nn.GroupNorm(_num_groups(dim), dim),
            nn.GELU(),
            nn.Conv2d(dim, dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_num_groups(dim), dim),
            nn.GELU(),
            nn.Conv2d(dim, dim * 4, kernel_size=3, padding=1),
            nn.PixelShuffle(2),
            nn.GroupNorm(_num_groups(dim), dim),
            nn.GELU(),
            nn.Conv2d(dim, out_dim, kernel_size=3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _num_groups(channels: int) -> int:
    for groups in (32, 16, 8, 4, 2, 1):
        if channels % groups == 0:
            return groups
    return 1


class AxialRoPE2D(nn.Module):
    """2D axial rotary embedding on metric BEV coordinates (meters).

    head_dim is split half/half between the x- and y-axis; each half holds
    head_dim//4 rotation pairs with log-spaced wavelengths in
    [min_wavelength, max_wavelength] meters. Q and K are each rotated by their
    OWN coordinates, so attention logits depend only on the RELATIVE
    displacement query<->key in the shared metric frame — no additive bias
    tensor, which keeps SDPA flash-eligible.
    """

    def __init__(self, head_dim: int, min_wavelength: float = 2.0,
                 max_wavelength: float = 224.0):
        super().__init__()
        if head_dim % 4 != 0:
            raise ValueError(f"AxialRoPE2D needs head_dim % 4 == 0, got {head_dim}")
        num_freq = head_dim // 4
        wavelengths = torch.logspace(
            math.log10(min_wavelength), math.log10(max_wavelength), num_freq)
        self.register_buffer("inv_freq", 2.0 * math.pi / wavelengths, persistent=False)

    def rotate(self, x: torch.Tensor, coords: torch.Tensor,
               heads_first: bool = True) -> torch.Tensor:
        # x: (B, nH, N, head_dim) if heads_first else (B, N, nH, head_dim);
        # coords: (N, 2) or (B, N, 2) in meters.
        if coords.dim() == 2:
            coords = coords.unsqueeze(0)
        inv_freq = self.inv_freq.to(torch.float32)
        # rotation pairs 0..f-1 use the x-coordinate, pairs f..2f-1 the y-coordinate
        ang = torch.cat([coords[..., 0:1].to(torch.float32) * inv_freq,
                         coords[..., 1:2].to(torch.float32) * inv_freq], dim=-1)
        # broadcast over the heads axis: (B, 1, N, hd/2) or (B, N, 1, hd/2)
        cos = ang.cos().unsqueeze(1 if heads_first else 2).to(x.dtype)
        sin = ang.sin().unsqueeze(1 if heads_first else 2).to(x.dtype)
        xp = x.unflatten(-1, (-1, 2))              # (..., head_dim/2, 2)
        x1, x2 = xp[..., 0], xp[..., 1]
        out = torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
        return out.flatten(-2)


def _rope_mha(q, k, v, num_heads, mask=None, dropout=0.0, training=False):
    """(B,S,C) self-attention through SDPA. q/k already carry any RoPE rotation."""
    B, Sq, C = q.shape
    Sk = k.shape[1]
    hd = C // num_heads
    q = q.view(B, Sq, num_heads, hd).transpose(1, 2)          # (B,nH,Sq,hd)
    k = k.view(B, Sk, num_heads, hd).transpose(1, 2)
    v = v.view(B, Sk, num_heads, hd).transpose(1, 2)
    out = F.scaled_dot_product_attention(
        q, k, v, attn_mask=mask, dropout_p=dropout if training else 0.0)
    return out.transpose(1, 2).reshape(B, Sq, C)


class _LocalTemporalAttention(nn.Module):
    """Space-time attention restricted to a WxW spatial neighbourhood, across all T slots.

    3D RoPE on (gx, gy, slot). Query (t,i,j) attends every slot at spatial offsets within
    +-(W//2): T*W*W keys per query instead of T*N.

    Past slots are already warped into the current ego frame, so the window only has to cover the object's own
    displacement: at 4 m tokens and 0.5 s between slots, +-2 cells (W = 5) covers 16 m/s.

    Padding: neighbours outside the grid are zero-filled by unfold, which would still receive
    softmax mass (a zero key gives logit 0, not -inf), so they are masked explicitly.
    """

    def __init__(self, dim: int, num_heads: int, dropout: float,
                 rope: Optional["AxialRoPE3D"] = None, window: int = 5):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim {dim} not divisible by num_heads {num_heads}")
        if window < 1 or window % 2 == 0:
            raise ValueError(f"local temporal window must be odd and >= 1, got {window}")
        self.dim, self.num_heads = dim, num_heads
        self.head_dim = dim // num_heads
        self.window = int(window)
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)
        self.rope = rope
        # attention matmuls in bf16 on GPU (projections / residuals stay in the caller's dtype)
        self.attn_dtype = torch.bfloat16
        self._mask_cache = {}

    def _valid_mask(self, h, w, T, device):
        """(N, T*W*W) bool — False where unfold padded outside the grid."""
        key = (h, w, T, device)
        if key not in self._mask_cache:
            ones = torch.ones(1, 1, h, w, device=device)
            m = F.unfold(ones, self.window, padding=self.window // 2)      # (1, W*W, N)
            m = m[0].transpose(0, 1).bool()                                # (N, W*W)
            self._mask_cache[key] = m.repeat(1, T)                         # (N, T*W*W)
        return self._mask_cache[key]

    def forward(self, cur, all_flat, q_coords, k_coords, key_mask=None, grid_hw=None):
        """cur/all_flat: (B, T*N, C) in "all" query mode. grid_hw: (h, w) of ONE slot."""
        if grid_hw is None:
            raise ValueError("_LocalTemporalAttention needs grid_hw to build neighbourhoods")
        h, w = int(grid_hw[0]), int(grid_hw[1])
        N = h * w
        B, S, C = all_flat.shape
        if S % N:
            raise ValueError(f"flat length {S} is not a multiple of the {h}x{w} grid")
        T = S // N
        if cur.shape[1] != S:
            raise ValueError("local temporal attention supports the 'all' query mode only")
        nH, hd = self.num_heads, self.head_dim

        q = self.q_proj(cur).view(B, S, nH, hd)
        k = self.k_proj(all_flat).view(B, S, nH, hd)
        v = self.v_proj(all_flat).view(B, S, nH, hd)
        if self.rope is not None:
            q = self.rope.rotate(q, q_coords, heads_first=False)
            k = self.rope.rotate(k, k_coords, heads_first=False)

        ad = self.attn_dtype if cur.is_cuda else torch.float32

        def _gather(x):
            # (B, T*N, nH, hd) -> (B, N, T*W*W, nH, hd) neighbourhood per spatial position
            x = x.reshape(B, T, N, nH * hd).permute(0, 1, 3, 2).reshape(B * T, nH * hd, h, w)
            x = F.unfold(x, self.window, padding=self.window // 2)          # (B*T, C*W*W, N)
            x = x.view(B, T, nH * hd, self.window ** 2, N)
            return x.permute(0, 4, 1, 3, 2).reshape(B, N, T * self.window ** 2, nH, hd)

        kk, vv = _gather(k), _gather(v)
        q_ = q.reshape(B, T, N, nH, hd).permute(0, 2, 3, 1, 4).reshape(B * N, nH, T, hd).to(ad)
        kk = kk.permute(0, 1, 3, 2, 4).reshape(B * N, nH, T * self.window ** 2, hd).to(ad)
        vv = vv.permute(0, 1, 3, 2, 4).reshape(B * N, nH, T * self.window ** 2, hd).to(ad)

        mask = self._valid_mask(h, w, T, cur.device)                        # (N, T*W*W)
        mask = mask[None, :, None, None, :].expand(B, N, 1, 1, T * self.window ** 2)
        mask = mask.reshape(B * N, 1, 1, T * self.window ** 2)
        if key_mask is not None:
            # single-channel unfold: _gather assumes nH*hd channels, a validity mask has one
            km = key_mask.reshape(B, T, N).to(torch.float32).reshape(B * T, 1, h, w)
            km = F.unfold(km, self.window, padding=self.window // 2)        # (B*T, W*W, N)
            km = km.view(B, T, self.window ** 2, N).permute(0, 3, 1, 2).reshape(
                B * N, 1, 1, T * self.window ** 2)
            mask = mask & (km > 0.5)

        out = F.scaled_dot_product_attention(
            q_, kk, vv, attn_mask=mask, dropout_p=self.drop.p if self.training else 0.0)
        out = out.to(cur.dtype).reshape(B, N, nH, T, hd).permute(0, 3, 1, 2, 4).reshape(B, S, C)
        return self.out_proj(out)


class AxialRoPE3D(nn.Module):
    """3D axial rotary embedding on (x, y, t) coordinates.

    head_dim/2 rotation pairs are split into (n_xy, n_xy, t_pairs) groups for the
    x-, y- and t-axis; each group holds log-spaced wavelengths in its own units
    (grid cells for x/y, slots for t). Q and K are each rotated by their OWN
    coordinates, so attention logits depend only on the RELATIVE (dx, dy, dt)
    displacement — no additive bias, SDPA stays flash-eligible.
    """

    def __init__(self, head_dim: int, t_pairs: int = 4,
                 xy_min_wl: float = 2.0, xy_max_wl: float = 64.0,
                 t_min_wl: float = 2.0, t_max_wl: float = 16.0):
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"AxialRoPE3D needs an even head_dim, got {head_dim}")
        n_sp = head_dim // 2 - int(t_pairs)
        if n_sp <= 0 or n_sp % 2 != 0:
            raise ValueError(
                f"head_dim//2 - t_pairs must be positive and even, got {n_sp} "
                f"(head_dim={head_dim}, t_pairs={t_pairs})")
        wl_xy = torch.logspace(math.log10(xy_min_wl), math.log10(xy_max_wl), n_sp // 2)
        wl_t = torch.logspace(math.log10(t_min_wl), math.log10(t_max_wl), int(t_pairs))
        self.register_buffer("inv_freq_xy", 2.0 * math.pi / wl_xy, persistent=False)
        self.register_buffer("inv_freq_t", 2.0 * math.pi / wl_t, persistent=False)

    def rotate(self, x: torch.Tensor, coords: torch.Tensor,
               heads_first: bool = True) -> torch.Tensor:
        # x: (B, nH, N, head_dim) if heads_first else (B, N, nH, head_dim);
        # coords: (N, 3) or (B, N, 3) = (x, y, t) in cells / slots.
        if coords.dim() == 2:
            coords = coords.unsqueeze(0)
        fxy = self.inv_freq_xy.to(torch.float32)
        ft = self.inv_freq_t.to(torch.float32)
        ang = torch.cat([coords[..., 0:1].to(torch.float32) * fxy,
                         coords[..., 1:2].to(torch.float32) * fxy,
                         coords[..., 2:3].to(torch.float32) * ft], dim=-1)
        cos = ang.cos().unsqueeze(1 if heads_first else 2).to(x.dtype)
        sin = ang.sin().unsqueeze(1 if heads_first else 2).to(x.dtype)
        xp = x.unflatten(-1, (-1, 2))              # (..., head_dim/2, 2)
        x1, x2 = xp[..., 0], xp[..., 1]
        out = torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
        return out.flatten(-2)


class _RoPESpatialBlock(nn.Module):
    """Pre-LN factorized space-time block: RoPE spatial self-attn per frame -> local space-time
    temporal attention over all slots -> FFN.

    Axial RoPE on the grid index, no additive PE. AdaLN from each frame's ego status (zero-init) modulates the
    spatial attention input.
    """

    def __init__(self, dim, num_heads, ffn_dim, dropout, rope, status_dim=4,
                 temporal: Optional[nn.Module] = None):
        super().__init__()
        self.dim, self.num_heads = dim, num_heads
        self.rope = rope
        self.s_norm = nn.LayerNorm(dim)
        self.s_qkv = nn.Linear(dim, 3 * dim)
        self.s_out = nn.Linear(dim, dim)
        self.temporal = temporal
        self.t_norm = nn.LayerNorm(dim)
        self.ffn_norm = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, ffn_dim), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(ffn_dim, dim))
        self.drop = float(dropout)
        # AdaLN (gamma, beta) of the spatial attention input, 2*dim wide; zero-init output = identity at start
        self.status_encoder = StatusAttentionEncoder(4, dim, group_dim=status_dim - 4)
        self.status_out = nn.Linear(dim, 2 * dim)
        nn.init.zeros_(self.status_out.weight)
        nn.init.zeros_(self.status_out.bias)

    def _status_params(self, status):
        """(N, status_dim) -> (N, 2*dim) AdaLN params."""
        status = status.to(torch.float32)
        return self.status_out(F.silu(self.status_encoder(status)))

    def forward_st(self, z, coords, k_coords3, status_all, key_mask):
        """Factorized space-time path over ALL slots.

        z: (B,T,N,C) warped-aligned tokens, current LAST. coords: (N,2) grid index.
        k_coords3: (T*N,3) = (i,j,slot). status_all: (B,T,status_dim).
        key_mask: (B,T*N) bool — invalid slots/cells are masked as KEYS every block, so
        their (garbage) query-side updates can never contaminate valid tokens."""
        B, T, N, C = z.shape
        nH, hd = self.num_heads, C // self.num_heads
        # ---- per-frame spatial self-attn
        xs = z.reshape(B * T, N, C)
        xn = self.s_norm(xs)
        # the encoder is per-sample, so fold the frame axis in
        p = self._status_params(status_all.reshape(B * T, -1)).to(xn.dtype)
        gamma, beta = p.reshape(B * T, 1, -1).chunk(2, dim=-1)
        xn = xn * (1.0 + gamma) + beta
        q, k, v = self.s_qkv(xn).chunk(3, dim=-1)
        q = self.rope.rotate(q.view(B * T, N, nH, hd), coords, heads_first=False).reshape(B * T, N, C)
        k = self.rope.rotate(k.view(B * T, N, nH, hd), coords, heads_first=False).reshape(B * T, N, C)
        xs = xs + self.s_out(_rope_mha(q, k, v, nH, dropout=self.drop, training=self.training))
        # ---- local space-time temporal attention (T*N queries AND keys)
        zf = xs.reshape(B, T * N, C)
        zn = self.t_norm(zf)
        # the window is built on the slot's own grid; derive it from the coords
        grid_hw = (int(coords[:, 0].max()) + 1, int(coords[:, 1].max()) + 1)
        zf = zf + self.temporal(zn, all_flat=zn, q_coords=k_coords3, k_coords=k_coords3,
                                key_mask=key_mask, grid_hw=grid_hw)
        # ---- FFN on all slots
        zf = zf + self.ffn(self.ffn_norm(zf))
        return zf.reshape(B, T, N, C)


class TemporalFusion(nn.Module):
    """Patchify the current 1 m BEV and the past 1 m BEVs warped into the current ego frame -> N x factorized
    space-time block over all slots -> pixel-shuffle decoder on the current slot -> 1 m residual behind a zero-init
    residual_gate. last_current_tokens (B,C,h,w), the current slot, is read by the motion and meta-action heads.
    """

    def __init__(self, embed_dims, config):
        super().__init__()
        self.embed_dims = embed_dims
        self.pc_range = config.pc_range
        self.patch_size = int(config.scene_token_patch_size)
        self.token_dim = int(config.scene_token_dim)
        self.num_blocks = int(config.scene_token_rope_num_blocks)
        self.num_heads = int(config.scene_token_num_heads)
        self.ffn_dim = int(config.scene_token_ffn_dim)
        self.dropout = float(config.scene_token_dropout)
        self.status_dim = int(config.scene_token_status_dim)

        if embed_dims != self.token_dim:
            self.input_proj = nn.Conv2d(embed_dims, self.token_dim, kernel_size=1)
        else:
            self.input_proj = nn.Identity()
        self.tokenizer = nn.Conv2d(self.token_dim, self.token_dim,
                                   kernel_size=self.patch_size, stride=self.patch_size, bias=False)
        self.token_norm = nn.GroupNorm(_num_groups(self.token_dim), self.token_dim)
        self.token_act = nn.GELU()

        hd = self.token_dim // self.num_heads
        self.spatial_rope = AxialRoPE2D(
            hd, float(config.scene_token_rope_spatial_min_wl),
            float(config.scene_token_rope_spatial_max_wl))

        self.temporal_rope3d = AxialRoPE3D(
            hd,
            t_pairs=int(config.scene_token_rope_temporal_t_pairs),
            xy_min_wl=float(config.scene_token_rope_spatial_min_wl),
            xy_max_wl=float(config.scene_token_rope_spatial_max_wl),
            t_min_wl=float(config.scene_token_rope_temporal_t_min_wl),
            t_max_wl=float(config.scene_token_rope_temporal_t_max_wl))

        # odd W: each query reaches its WxW spatial neighbourhood, across all T slots.
        self.temporal_local_window = int(config.scene_token_rope_temporal_local)

        def _make_temporal():
            m = _LocalTemporalAttention(
                self.token_dim, self.num_heads, self.dropout, self.temporal_rope3d,
                window=self.temporal_local_window)
            # zero-init out_proj: the temporal attention starts as a no-op
            nn.init.zeros_(m.out_proj.weight)
            nn.init.zeros_(m.out_proj.bias)
            return m

        self.blocks = nn.ModuleList([
            _RoPESpatialBlock(self.token_dim, self.num_heads, self.ffn_dim, self.dropout,
                              self.spatial_rope, self.status_dim, temporal=_make_temporal())
            for _ in range(self.num_blocks)])

        self.decoder = _PixelShuffleSceneDecoder(self.token_dim, embed_dims, self.patch_size)
        self.residual_gate = nn.Parameter(torch.zeros(()))

        self._coord_cache = {}
        self.last_current_tokens = None

    def _grid_coords(self, H, W, device):
        key = (H, W, device)
        if key not in self._coord_cache:
            ys = torch.arange(H, device=device, dtype=torch.float32)
            xs = torch.arange(W, device=device, dtype=torch.float32)
            gy, gx = torch.meshgrid(ys, xs, indexing="ij")
            self._coord_cache[key] = torch.stack([gy.reshape(-1), gx.reshape(-1)], dim=-1)
        return self._coord_cache[key]

    def _all_status(self, status_feature, B, T, device):
        """(B,T,D) per-slot status for the space-time path, slots oldest-first + current."""
        if status_feature is None:
            raise ValueError("the scene-token AdaLN requires status_feature")
        s = status_feature
        if s.dim() == 2:
            s = s[:, None, :].expand(-1, T, -1)
        elif s.dim() == 3:
            s = s[:, -T:, :]
        if s.shape[0] != B or s.shape[1] != T or s.shape[-1] != self.status_dim:
            raise ValueError(f"status_feature shape {tuple(s.shape)} incompatible "
                             f"with B={B}, T={T}, status_dim={self.status_dim}")
        return s.to(device=device, dtype=torch.float32)

    def _warp_tokens(self, tok, transform_matrix):
        """Warp a past map (B,C,h,w) into the CURRENT ego frame + validity mask.

        transform_matrix: (B,3,3) current->past metric transform (the rel_poses element).
        The grid covers pc_range at its own cell size, so pix2meter is built at the map's
        resolution. Returns (warped (B,C,h,w), valid (B,h,w) bool: sampled inside
        the source grid)."""
        B, C, H, W = tok.shape
        device = tok.device
        x_min, y_min = self.pc_range[0], self.pc_range[1]
        x_max, y_max = self.pc_range[3], self.pc_range[4]
        dx, dy = (x_max - x_min) / float(H), (y_max - y_min) / float(W)
        pix2meter = torch.tensor([[dx, 0, x_min + 0.5 * dx], [0, dy, y_min + 0.5 * dy], [0, 0, 1]],
                                 device=device, dtype=torch.float32)
        tf = torch.inverse(pix2meter).unsqueeze(0) @ transform_matrix.to(torch.float32) \
            @ pix2meter.unsqueeze(0)                                        # (B,3,3) pix->pix
        ii = torch.arange(H, device=device, dtype=torch.float32)
        jj = torch.arange(W, device=device, dtype=torch.float32)
        gi, gj = torch.meshgrid(ii, jj, indexing="ij")
        grid = torch.stack([gi, gj, torch.ones_like(gi)], dim=-1).reshape(-1, 3)  # (N,3)
        src = torch.einsum("bij,nj->bni", tf, grid).reshape(B, H, W, 3)
        si, sj = src[..., 0], src[..., 1]
        eps = 1e-3   # fp32 inverse() noise must not flag boundary cells OOR
        valid = (si >= -eps) & (si <= H - 1 + eps) & (sj >= -eps) & (sj <= W - 1 + eps)
        # grid_sample: last dim of grid = (x=width idx, y=height idx), normalized [-1,1]
        gs = torch.stack([sj / (W - 1) * 2 - 1, si / (H - 1) * 2 - 1], dim=-1)
        warped = F.grid_sample(tok.to(torch.float32), gs, mode="bilinear", align_corners=True,
                               padding_mode="zeros").to(tok.dtype)
        return warped, valid

    def forward(self, current, past_bevs, past_rel_poses, status_feature):
        """current: (B,C,H,W) current-frame 1 m BEV.
        past_bevs:   P past 1 m BEVs (B,C,H,W), oldest first — warped at 1 m FEATURE
                     resolution, then tokenized with the CURRENT tokenizer.
        past_rel_poses: P x (B,3,3) current->past transforms.
        status_feature: (B,[T,]status_dim) ego status for the AdaLN."""
        B, C, H_full, W_full = current.shape
        device = current.device

        x = self.token_act(self.token_norm(self.tokenizer(self.input_proj(current))))
        _, Cd, H, W = x.shape
        N = H * W
        x = x.flatten(2).transpose(1, 2)                       # (B, N, C)
        coords = self._grid_coords(H, W, device)               # (N, 2) grid index

        P = len(past_bevs)
        warped, valids = [], []
        for p in range(P):
            # warp at 1 m, then tokenize; a token is valid if >= half of its 1 m cells sampled inside the source grid
            w_bev, v1m = self._warp_tokens(past_bevs[p].detach(),
                                           past_rel_poses[p])
            w_tok = self.token_act(self.token_norm(
                self.tokenizer(self.input_proj(w_bev))))
            w_val = F.avg_pool2d(v1m[:, None].to(torch.float32),
                                 self.patch_size).squeeze(1) > 0.5
            warped.append(w_tok.flatten(2).transpose(1, 2))          # (B,N,C)
            valids.append(w_val.reshape(B, N))

        # reference slot: the current frame was never warped, so it is all valid
        ref_ok = torch.ones(B, N, dtype=torch.bool, device=device)
        key_mask = torch.cat(valids + [ref_ok], dim=1)
        slot = torch.arange(P + 1, device=device, dtype=torch.float32)
        k_coords = torch.cat(
            [coords.repeat(P + 1, 1), slot.repeat_interleave(N)[:, None]], dim=-1)
        # all slots are refined in every block, only the current slot feeds the heads; invalid cells stay masked as keys
        z = torch.stack(warped + [x], dim=1)                     # (B,T,N,C)
        status_all = self._all_status(status_feature, B, P + 1, device)
        for blk in self.blocks:
            z = blk.forward_st(z, coords, k_coords,
                               status_all=status_all, key_mask=key_mask)
        x = z[:, -1]
        current_tokens = x.transpose(1, 2).reshape(B, Cd, H, W).contiguous()
        self.last_current_tokens = current_tokens

        d = self.decoder(current_tokens)
        if d.shape[-2:] != (H_full, W_full):
            d = F.interpolate(d, size=(H_full, W_full), mode="bilinear", align_corners=False)
        return current + self.residual_gate.to(current.dtype) * d.to(current.dtype)
