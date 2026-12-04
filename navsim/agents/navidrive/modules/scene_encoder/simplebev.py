"""SimpleBEV view transformer (Scene Encoder, paper Sec. 3.2); no depth prediction.

Every BEV cell stacks ``num_z`` reference points along z, projects them into the top-K cameras and samples each
pyramid level there (masked mean over the cameras). One camera-independent query per cell, built from the grid
coordinates, attends to these samples; the keys carry a ray-direction PE. K/V depend only on the sampled features, so
they are built once and shared by all ``num_layers`` layers. Each layer runs a Swin W-MSA / SW-MSA BEV self-attention
(shifted windows on odd layers) before the cross-attention.
"""
from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


# ----------------------------------------------------------------------------------
# Geometry helpers
# ----------------------------------------------------------------------------------
def generate_grid(height: int, width: int) -> torch.Tensor:
    """Normalized homogeneous pixel grid, shape (1, 3, height, width)."""
    xs = torch.linspace(0, 1, width)
    ys = torch.linspace(0, 1, height)
    indices = torch.stack(torch.meshgrid((xs, ys), indexing='xy'), 0)   # (2, h, w)
    indices = F.pad(indices, (0, 0, 0, 0, 0, 1), value=1)               # (3, h, w)
    return indices[None]                                                # (1, 3, h, w)


def bev_view_matrix(h, w, x_min, y_min, x_max, y_max, offset=0.0) -> torch.Tensor:
    """2D view matrix mapping the metric region [x_min,x_max] x [y_min,y_max] to a (h, w)
    BEV image: x_max->top, x_min->bottom, y_max->left, y_min->right."""
    sx = h / float(x_max - x_min)   # meters -> pixels along height (x)
    sy = w / float(y_max - y_min)   # meters -> pixels along width  (y)
    return torch.tensor([
        [0.0, -sy, sy * y_max],
        [-sx, 0.0, sx * x_max + h * offset],
        [0.0, 0.0, 1.0],
    ])


@torch.no_grad()
def bev2image_sampling(points, I, E, height, width):
    """Project BEV points into every camera image.

    Args:
        points: (Q, 3) ego-frame (x, y, z)
        I:      (B, N, 3, 3) intrinsics
        E:      (B, N, 4, 4) ego->camera extrinsics
    Returns:
        coords: (B, N, Q, 2) normalized [0,1] image coords
        mask:   (B, N, Q, 1) in-image visibility
    """
    q = points.shape[0]
    b, n = I.shape[:2]
    points = torch.cat([points, torch.ones_like(points[..., :1])], -1)
    intrin_mat = F.pad(I, (0, 1, 0, 1), value=0)
    intrin_mat[..., -1, -1] = 1.0
    points = points.view(1, 1, q, 4).repeat(b, n, 1, 1).unsqueeze(-1)
    with torch.autocast("cuda", enabled=False):
        point2image = (intrin_mat @ E).view(b, n, 1, 4, 4).repeat(1, 1, q, 1, 1)
        sample_points = (point2image @ points).squeeze(-1)              # (B, N, Q, 4)

    eps = 1e-5
    mask = sample_points[..., 2:3] > eps
    sample_points = sample_points[..., 0:2] / sample_points[..., 2:3].clamp(min=eps)
    sample_points[..., 0] /= width
    sample_points[..., 1] /= height
    mask = (mask & (sample_points[..., 0:1] > 0.0) & (sample_points[..., 0:1] < 1.0)
            & (sample_points[..., 1:2] > 0.0) & (sample_points[..., 1:2] < 1.0))
    mask = torch.nan_to_num(mask)
    return sample_points, mask


# ----------------------------------------------------------------------------------
# Encoder
# ----------------------------------------------------------------------------------
class SimpleBEVEncoder(nn.Module):
    """``feat_dim`` must equal ``dim``: the K/V projections read the sampled image feature at width ``dim``."""

    def __init__(
        self,
        *,
        feat_dim: int,
        dim: int,
        backbone_output_shapes: List[List[int]],
        bev_height: int,
        bev_width: int,
        pc_range: List[float],
        image_size,                       # (image_height, image_width)
        heads: int = 8,
        dim_head: int = 32,
        qkv_bias: bool = True,
        topk: int = 2,
        num_z: int = 4,
        num_layers: int = 2,
        offset: float = 0.0,
        window_size: int = 8,
    ):
        super().__init__()
        self.dim = dim
        self.heads = heads
        self.dim_head = dim_head
        self.topk = topk
        self.num_layers = num_layers
        self.num_scales = len(backbone_output_shapes)
        self.image_size = tuple(image_size)

        # ---- BEV grid in ego frame ----
        grid = generate_grid(bev_height, bev_width).squeeze(0)          # (3, H, W)
        grid[0] = bev_width * grid[0]
        grid[1] = bev_height * grid[1]
        V = bev_view_matrix(bev_height, bev_width,
                            pc_range[0], pc_range[1], pc_range[3], pc_range[4], offset)
        with torch.autocast("cuda", enabled=False):
            V_inv = torch.FloatTensor(V).inverse()
            grid = V_inv @ rearrange(grid, "d h w -> d (h w)")
            grid = rearrange(grid, "d (h w) -> d h w", h=bev_height, w=bev_width)
        self.register_buffer("grid", grid, persistent=False)

        # ---- reference heights: num_z evenly spaced over [z_min + 0.5, z_max - 0.5] m ----
        self.num_z = int(num_z)
        z_min, z_max = float(pc_range[2]), float(pc_range[5])
        span = z_max - z_min
        zs = torch.linspace(0.5, span - 0.5, self.num_z) / span
        pillar_heights = (zs * span + z_min).tolist()
        self.pillar_heights = [float(z) for z in pillar_heights]

        # ---- per-scale image-plane buffers (for ray reconstruction) ----
        self.scale_feat_shapes = []
        for sidx, feat_shape in enumerate(backbone_output_shapes):
            feat_h, feat_w = feat_shape
            self.scale_feat_shapes.append((feat_h, feat_w))
            plane = generate_grid(feat_h, feat_w)[None]
            plane[:, :, 0] *= self.image_size[1]
            plane[:, :, 1] *= self.image_size[0]
            self.register_buffer(f"image_plane_{sidx}", plane, persistent=False)

        # ---- learnable BEV xy embedding ----
        self.bev_embed = nn.Conv2d(2, dim, 1)

        # ---- iterative attention modules ----
        inner = heads * dim_head
        ffn_h = 2 * dim
        norm = nn.LayerNorm
        ns, nl = self.num_scales, num_layers
        # per layer (these iterate): query projection, output projection, FFN
        self.skv_to_q = nn.ModuleList(
            [nn.Sequential(norm(dim), nn.Linear(dim, inner, bias=qkv_bias)) for _ in range(nl)])
        self.skv_proj = nn.ModuleList([nn.Linear(inner, dim) for _ in range(nl)])
        self.skv_prenorm = nn.ModuleList([norm(dim) for _ in range(nl)])
        self.skv_mlp = nn.ModuleList(
            [nn.Sequential(nn.Linear(dim, ffn_h), nn.GELU(), nn.Linear(ffn_h, dim)) for _ in range(nl)])
        self.skv_postnorm = nn.ModuleList([norm(dim) for _ in range(nl)])
        self.skv_scale = dim_head ** -0.5

        # ---- windowed BEV self-attention (Swin W-MSA/SW-MSA), per layer ----
        self.window_size = int(window_size)
        self._shift_mask_cache = {}              # (H, W, shift) -> attn mask (lazy, per device)
        self.win_norm = nn.ModuleList([norm(dim) for _ in range(nl)])
        self.win_qkv = nn.ModuleList(
            [nn.Linear(dim, 3 * inner, bias=qkv_bias) for _ in range(nl)])
        self.win_proj = nn.ModuleList([nn.Linear(inner, dim) for _ in range(nl)])

        # ---- cross-attention K/V projections per scale, shared across layers ----
        self.k_proj = nn.ModuleList([nn.Linear(dim, inner) for _ in range(ns)])
        self.v_proj = nn.ModuleList([nn.Linear(dim, inner) for _ in range(ns)])
        # geometry PE: ray dir (4) -> dim_head, added to the key content (shared across heads).
        self.geom_proj = nn.Linear(4, dim_head, bias=False)

        # K/V and the query-key logits in bf16; geometry, softmax and the value sum stay fp32
        self._attn_lowp = torch.bfloat16

    # ------------------------------------------------------------------
    # Projection / sampling
    # ------------------------------------------------------------------
    @torch.no_grad()
    def _project_and_topk(self, I_, E_):
        """Project the BEV grid at each pillar height, then pick top-K cameras per query.

        Returns:
            norm_coords: (B, N, Q, num_z, 2)  normalized [0,1] image coords per height
            topk_cam:    (B, K, Q)            top-K camera indices per query
            topk_mask:   (B, K, Q, num_z)     per-height visibility at the top-K cameras
        """
        bev_pts = self.grid.reshape(3, -1).transpose(0, 1).clone()      # (Q, 3): (x, y, 1)
        coords_per_h, mask_per_h = [], []
        for z in self.pillar_heights:
            pts = bev_pts.clone()
            pts[:, -1] = z
            coords_z, mask_z = bev2image_sampling(
                pts, I_, E_, self.image_size[0], self.image_size[1])
            coords_per_h.append(coords_z)
            mask_per_h.append(mask_z)
        norm_coords = torch.stack(coords_per_h, dim=3)                  # (B, N, Q, num_z, 2)
        proj_mask = torch.stack(mask_per_h, dim=3)                      # (B, N, Q, num_z, 1)
        B, N, Q = proj_mask.shape[:3]

        if self.topk >= N:
            # every camera, in natural order; the masked camera mean averages the visible ones
            topk_cam = torch.arange(N, device=proj_mask.device).view(1, N, 1).expand(B, N, Q).contiguous()
            topk_mask = proj_mask.squeeze(-1)                           # (B, N, Q, num_z)
        else:
            # rank cameras by visibility summed over pillar heights, keep top-K
            cam_score = proj_mask.squeeze(-1).float().sum(dim=3).permute(0, 2, 1)  # (B, Q, N)
            _, topk_idx = cam_score.topk(self.topk, dim=-1)
            topk_cam = topk_idx.permute(0, 2, 1)                       # (B, K, Q)
            Zp = proj_mask.shape[3]
            idx_m = topk_cam[:, :, :, None, None].expand(-1, -1, -1, Zp, 1)
            topk_mask = torch.gather(proj_mask, 1, idx_m).squeeze(-1)  # (B, K, Q, num_z)
        return norm_coords, topk_cam, topk_mask

    def _rays_at_scale(self, sidx, I_inv, E_inv):
        """Ego-frame ray directions for every pixel of scale ``sidx``, homogeneous (4 ch).
        Returns (B*N, 4, h, w)."""
        plane = getattr(self, f"image_plane_{sidx}")
        _, _, _, h, w = plane.shape
        pixel_flat = rearrange(plane, "... h w -> ... (h w)")
        with torch.autocast("cuda", enabled=False):
            cam = I_inv @ pixel_flat
            cam = F.pad(cam, (0, 0, 0, 1, 0, 0, 0, 0), value=1)
            d_rays = E_inv @ cam
            return rearrange(d_rays, "b n d (h w) -> (b n) d h w", h=h, w=w)

    def _query_embeddings(self, b):
        """Camera-independent BEV query: L2-normalised ``bev_embed`` of the grid xy, (B, D, H, W)."""
        world = self.grid[:2]
        bev_emb = self.bev_embed(world[None])                        # (1, D, H, W) camera-independent
        bev_emb = bev_emb / (bev_emb.norm(dim=1, keepdim=True) + 1e-7)
        query_pos = bev_emb.expand(b, -1, -1, -1)                    # (B, D, H, W)
        return query_pos

    # ------------------------------------------------------------------
    # Windowed BEV self-attention
    # ------------------------------------------------------------------
    def _shift_attn_mask(self, H, W, ws, shift, device):
        """Swin SW-MSA attention mask for a (H, W) grid windowed at ``ws`` with cyclic
        ``shift``. Returns (nW, ws*ws, ws*ws): 0 where the two tokens belong to the same
        original (pre-roll) region, -100 otherwise. Cached per (H, W, shift) and device."""
        key = (H, W, shift)
        cached = self._shift_mask_cache.get(key)
        if cached is not None and cached.device == device:
            return cached
        img_mask = torch.zeros(1, H, W, 1, device=device)
        spans = (slice(0, -ws), slice(-ws, -shift), slice(-shift, None))
        cnt = 0
        for hs in spans:
            for wspan in spans:
                img_mask[:, hs, wspan, :] = cnt
                cnt += 1
        mw = rearrange(img_mask, 'b (nh p) (nw q) c -> (b nh nw) (p q) c',
                       p=ws, q=ws).squeeze(-1)            # (nW, ws*ws)
        attn_mask = mw.unsqueeze(1) - mw.unsqueeze(2)      # (nW, t, t)
        attn_mask = attn_mask.masked_fill(attn_mask != 0, -100.0).masked_fill(attn_mask == 0, 0.0)
        self._shift_mask_cache[key] = attn_mask
        return attn_mask

    def _window_self_attn(self, x, li):
        """Windowed BEV self-attention (residual, Swin W-MSA/SW-MSA). x: (B,dim,H,W) -> same."""
        B, d, H, W = x.shape
        ws = self.window_size
        assert H % ws == 0 and W % ws == 0, \
            f"BEV ({H}x{W}) must be divisible by window_size {ws}"
        shift = (ws // 2) if (li % 2 == 1) else 0                       # Swin shifted windows on odd layers

        def norm_windows(feat):
            xn = self.win_norm[li](rearrange(feat, 'b d H W -> b (H W) d'))
            xn = rearrange(xn, 'b (H W) d -> b H W d', H=H, W=W)
            if shift:
                xn = torch.roll(xn, shifts=(-shift, -shift), dims=(1, 2))
            return rearrange(xn, 'b (nh p) (nw q) d -> (b nh nw) (p q) d', p=ws, q=ws)

        xw = norm_windows(x)
        qkv = rearrange(self.win_qkv[li](xw), 'n t (three m hd) -> three n m t hd',
                        three=3, m=self.heads, hd=self.dim_head)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn_mask = None
        if shift:
            nW = (H // ws) * (W // ws)
            t = ws * ws
            mask = self._shift_attn_mask(H, W, ws, shift, x.device).to(q.dtype)  # (nW, t, t)
            attn_mask = mask[None].expand(B, -1, -1, -1).reshape(B * nW, t, -1).unsqueeze(1)
        o = rearrange(
            F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask),
            'n m t hd -> n t (m hd)')
        o = self.win_proj[li](o)
        o = rearrange(o, '(b nh nw) (p q) d -> b (nh p) (nw q) d',
                      b=B, nh=H // ws, nw=W // ws, p=ws, q=ws)
        if shift:
            o = torch.roll(o, shifts=(shift, shift), dims=(1, 2))
        return x + rearrange(o, 'b H W d -> b d H W')

    # ------------------------------------------------------------------
    # Cross-attention K/V
    # ------------------------------------------------------------------
    def _sample_kv(self, features, norm_coords, topk_cam, topk_mask, I_inv, E_inv):
        """Sample the image feature and the ray at the projection point of each (cell, z-height), masked mean over the
        top-K cameras. Returns per scale:
            sampled : (B, Q, Z, dim)        cam-meaned feature content
            geom    : (B, Q, Z, dim_head)   ray-direction geometry PE
            vis     : (B, Q, Z) bool        any-camera visibility
        """
        B, N = norm_coords.shape[:2]
        Q, Z = norm_coords.shape[2], norm_coords.shape[3]
        K = topk_cam.shape[1]
        # in the K/V projection weight dtype
        features = [f.to(self.k_proj[0].weight.dtype) for f in features]
        grid = (norm_coords * 2.0 - 1.0).reshape(B * N, Q * Z, 1, 2)       # [0,1] -> [-1,1]

        sampled_list, geom_list, vis_list = [], [], []
        for sidx in range(self.num_scales):
            feat_flat = rearrange(features[sidx], 'b n c h w -> (b n) c h w')   # (B*N, dim, h, w)
            C = feat_flat.shape[1]
            fs = F.grid_sample(feat_flat, grid, mode='bilinear',
                               padding_mode='zeros', align_corners=False)
            fs = fs.view(B, N, C, Q, Z)                                    # (B,N,dim,Q,Z)
            d_flat = self._rays_at_scale(sidx, I_inv, E_inv)               # (B*N, 4, h, w)
            rs = F.grid_sample(d_flat.float(), grid.float(), mode='bilinear',
                               padding_mode='zeros', align_corners=False)
            rs = rs.view(B, N, 4, Q, Z)

            idx_f = topk_cam.view(B, K, 1, Q, 1).expand(-1, -1, C, -1, Z)
            fs_k = torch.gather(fs, 1, idx_f)                              # (B,K,dim,Q,Z)
            idx_r = topk_cam.view(B, K, 1, Q, 1).expand(-1, -1, 4, -1, Z)
            rs_k = torch.gather(rs, 1, idx_r)                             # (B,K,4,Q,Z)
            m = topk_mask.view(B, K, 1, Q, Z).float()
            wnorm = m / m.sum(dim=1, keepdim=True).clamp(min=1.0)
            feat = (fs_k * wnorm).sum(dim=1)                              # (B,dim,Q,Z)
            ray = (rs_k * wnorm).sum(dim=1)                               # (B,4,Q,Z)
            vis = (topk_mask.view(B, K, Q, Z) > 0).any(dim=1)            # (B,Q,Z)

            sampled_list.append(feat.permute(0, 2, 3, 1).contiguous())    # (B,Q,Z,dim)
            geom_list.append(self.geom_proj(ray.permute(0, 2, 3, 1).contiguous()))  # (B,Q,Z,dim_head)
            vis_list.append(vis)
        return sampled_list, geom_list, vis_list

    def _project_kv(self, sampled_list, geom_list, vis_list):
        """Per-head K = content + geom PE, V = content. Returns per scale K_list / V_list (B*heads, Q, Z, dim_head) and
        the visibility mask mrep_list (B*heads, Q, Z)."""
        h_, w_ = self.heads, self.dim_head
        K_list, V_list, mrep_list = [], [], []
        for sidx in range(self.num_scales):
            s = sampled_list[sidx]                                        # (B,Q,Z,dim)
            B, Q, Z = s.shape[:3]
            kfeat = self.k_proj[sidx](s).view(B, Q, Z, h_, w_)
            vfeat = self.v_proj[sidx](s).view(B, Q, Z, h_, w_)
            kpe = kfeat + geom_list[sidx].unsqueeze(3)
            k = kpe.permute(0, 3, 1, 2, 4).reshape(B * h_, Q, Z, w_)
            v = vfeat.permute(0, 3, 1, 2, 4).reshape(B * h_, Q, Z, w_)
            m = vis_list[sidx].view(B, 1, Q, Z).expand(-1, h_, -1, -1).reshape(B * h_, Q, Z)
            K_list.append(k); V_list.append(v); mrep_list.append(m)
        return K_list, V_list, mrep_list

    def forward(self, img_feats, img_metas, bev_embedding):
        """img_feats: per scale (B, N, dim, h, w); bev_embedding: (B, dim, H, W) BEV queries -> BEV feature
        (B, dim, H, W)."""
        assert 'intrinsics' in img_metas and 'extrinsics' in img_metas, (
            "SimpleBEVEncoder requires img_metas['intrinsics'] and ['extrinsics']"
        )
        b, n = img_metas['intrinsics'].shape[:2]
        with torch.autocast("cuda", enabled=False):
            I_ = img_metas['intrinsics'].float()
            E_ = img_metas['extrinsics'].float()
            I_inv = I_.inverse()
            E_inv = E_.inverse()

        features = img_feats
        query_pos = self._query_embeddings(b)                          # (B, dim, H, W)

        norm_coords, topk_cam, topk_mask = self._project_and_topk(I_, E_)

        B = bev_embedding.shape[0]
        H, W = bev_embedding.shape[-2:]
        Q = H * W
        lowp = self._attn_lowp

        # ---- sample image features + build K/V ONCE (shared across layers) ----
        with torch.autocast("cuda", enabled=False):
            sampled_list, geom_list, vis_list = self._sample_kv(
                features, norm_coords, topk_cam, topk_mask, I_inv, E_inv)
            K_list, V_list, mrep_list = self._project_kv(sampled_list, geom_list, vis_list)
            K_list = [k.to(lowp) for k in K_list]
            V_list = [v.to(lowp) for v in V_list]

        # ---- attention layers ----
        x = bev_embedding
        for li in range(self.num_layers):
            x = self._window_self_attn(x, li)                         # BEV self-attn first
            query = x + query_pos                                     # (B, dim, H, W)
            with torch.autocast("cuda", enabled=False):
                q = self.skv_to_q[li](rearrange(query, 'b d h w -> b (h w) d').float())
                q = rearrange(q, 'b Q (m d) -> (b m) Q d', m=self.heads, d=self.dim_head)
                q = q.to(lowp)
                logits = []
                for i in range(self.num_scales):
                    lg = torch.einsum('b Q d, b Q p d -> b Q p', q, K_list[i]) * self.skv_scale
                    logits.append(lg.float().masked_fill(~mrep_list[i], -1e9))
                probs = torch.cat(logits, dim=-1).softmax(dim=-1)
                probs_list = torch.split(probs, [l.shape[-1] for l in logits], dim=-1)
                out = torch.zeros((B * self.heads, Q, self.dim_head),
                                  device=query.device, dtype=torch.float32)
                for i in range(self.num_scales):
                    out = out + torch.einsum('b Q p, b Q p d -> b Q d',
                                             probs_list[i], V_list[i].float())
                out = rearrange(out, '(b m) Q d -> b Q (m d)', m=self.heads)
            z = self.skv_proj[li](out)
            z = z + rearrange(x, 'b d H W -> b (H W) d')
            z = self.skv_prenorm[li](z)
            z = z + self.skv_mlp[li](z)
            z = self.skv_postnorm[li](z)
            x = rearrange(z, 'b (H W) d -> b d H W', H=H, W=W)
        # the grid runs from x_max / y_max; flip so that rows and columns start at x_min / y_min
        return torch.flip(x, dims=[-2, -1])
