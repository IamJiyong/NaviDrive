"""Scene Encoder, SD map (paper Sec. 3.2): road-type raster encoder + deformable BEV cross-attention.

Input: the cached SD-map feature of the current frame (ego-frame polylines, a road-type one-hot per polyline, a route
flag per point). The polylines are rasterised into a grid, encoded by a conv stack, and every BEV cell reads that grid
with deformable cross-attention.

Layouts: SD grids are (B, D, Y, X) -- rows follow y, columns follow x -- while the BEV feature is (B, D, X, Y).
SDMapCrossAttention.reference_points absorbs that transpose.
"""

import math
from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from navsim.agents.navidrive.modules.scene_encoder.detection import CustomMSDeformableAttention_v2


class SDMapConvEncoder(nn.Module):
    def __init__(self, dmodel: int, d_bev: int, d_input: int, d_kernel: int):
        super().__init__()
        self.conv1 = nn.Conv2d(d_input, d_bev, d_kernel, padding="same", padding_mode="replicate")
        self.conv2 = nn.Conv2d(d_bev, d_bev, d_kernel, padding="same", padding_mode="replicate")
        self.conv3 = nn.Conv2d(d_bev, d_bev, d_kernel, padding="same", padding_mode="replicate")
        self.emb = nn.Linear(d_bev, dmodel)
        self.route_embed = nn.Parameter(torch.zeros(d_bev))

    def forward(self, x: torch.Tensor, route: torch.Tensor) -> torch.Tensor:
        """route: (B, 1, H, W) 0/1 image; route cells get route_embed added after conv1."""
        with torch.autocast(device_type=x.device.type, enabled=False):
            x = self.conv1(x.float())
            x = x + route.float() * self.route_embed.view(1, -1, 1, 1)
            x = F.relu(x)
            x = F.relu(self.conv2(x))
            x = self.conv3(x)
            return self.emb(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


def rasterize_ways(ways: torch.Tensor, way_feats: torch.Tensor, height: int, width: int,
                   pc_range: Sequence[float]) -> torch.Tensor:
    """Max-composite per-way features along each polyline segment into a (H=y, W=x, C) image.

    Segments are sampled at <= 0.5 cell spacing so every crossed cell is drawn; points outside
    the patch are clamped to the border.
    way_feats (N, C) is drawn per way; (N, P, C) per point, each segment taking its start point's value.
    """
    image = way_feats.new_zeros((height, width, way_feats.shape[-1]))
    if ways.shape[0] == 0 or ways.shape[1] < 2:
        return image
    x_min, y_min, x_max, y_max = pc_range
    cells = torch.stack(((ways[..., 1] - y_min) / (y_max - y_min) * height,
                         (ways[..., 0] - x_min) / (x_max - x_min) * width), dim=-1)  # (N, P, 2) row, col
    start, end = cells[:, :-1], cells[:, 1:]                                          # (N, P-1, 2)
    steps = int(math.ceil(float((end - start).norm(dim=-1).max()) * 2.0)) + 1
    t = torch.linspace(0.0, 1.0, steps + 1, device=ways.device).view(1, 1, -1, 1)
    pts = start.unsqueeze(2) + (end - start).unsqueeze(2) * t                       # (N, P-1, S, 2)
    rows = pts[..., 0].long().clamp(0, height - 1).flatten(1)
    cols = pts[..., 1].long().clamp(0, width - 1).flatten(1)
    idx = (rows * width + cols).flatten()
    if way_feats.dim() == 3:
        feats = way_feats[:, :-1, None].expand(-1, -1, pts.shape[2], -1).reshape(-1, way_feats.shape[-1])
    else:
        feats = way_feats.repeat_interleave(rows.shape[1], dim=0)
    flat = image.view(height * width, -1)
    flat.scatter_reduce_(0, idx.unsqueeze(-1).expand_as(feats), feats, reduce="amax")
    return image


class SDMapRasterEncoder(nn.Module):
    """Road-type raster + route-flag cells -> conv encoder -> (B, D, Y, X)."""

    def __init__(self, *, pc_range: Sequence[float], grid_h: int, grid_w: int, dmodel: int = 256,
                 num_road_types: int = 8):
        super().__init__()
        self.pc_range = tuple(float(v) for v in pc_range)
        self.grid_h, self.grid_w = int(grid_h), int(grid_w)
        self.num_road_types = num_road_types
        self.bev_feat_enc = SDMapConvEncoder(dmodel, dmodel, num_road_types, 7)

    def forward(self, ways: List[torch.Tensor], road_types: List[torch.Tensor],
                routes: List[torch.Tensor]) -> torch.Tensor:
        """ways: B x (N_i, P, 2) ego-frame metres; road_types: B x (N_i,) long;
        routes: B x (N_i, P) 0/1, 1 = the point lies on the ego route. Returns the raster grid (B, D, Y, X)."""
        raster = torch.stack([
            rasterize_ways(wy.float(), F.one_hot(rt, self.num_road_types).float(), self.grid_h, self.grid_w,
                           self.pc_range)
            for wy, rt in zip(ways, road_types)])
        route_img = torch.stack([
            rasterize_ways(wy.float(), rt.float().unsqueeze(-1), self.grid_h, self.grid_w, self.pc_range)
            for wy, rt in zip(ways, routes)]).permute(0, 3, 1, 2)
        return self.bev_feat_enc(raster.permute(0, 3, 1, 2), route_img)


class SDMapCrossAttention(nn.Module):
    """Residual deformable cross-attention from every BEV cell into the SD raster grid."""

    def __init__(self, channels: int = 256, num_heads: int = 8, num_points: int = 8,
                 dropout: float = 0.0):
        super().__init__()
        self.channels = channels
        # one attention + query norm, kept in ModuleLists (the parameter names attentions.0 / query_norms.0)
        self.attentions = nn.ModuleList([
            CustomMSDeformableAttention_v2(embed_dims=channels, num_heads=num_heads, num_levels=1,
                                           num_points=num_points, dropout=dropout, batch_first=True)])
        self.query_norms = nn.ModuleList([nn.LayerNorm(channels)])

    @staticmethod
    def reference_points(height: int, width: int, device) -> torch.Tensor:
        # BEV row i is x and column j is y; the grid is sampled as (u=x->column, v=y->row).
        x = (torch.arange(height, device=device, dtype=torch.float32) + 0.5) / height
        y = (torch.arange(width, device=device, dtype=torch.float32) + 0.5) / width
        xx, yy = torch.meshgrid(x, y, indexing="ij")
        return torch.stack((xx, yy), dim=-1).reshape(1, height * width, 1, 2)

    def forward(self, bev: torch.Tensor, raster_grid: torch.Tensor) -> torch.Tensor:
        if bev.ndim != 4 or bev.shape[1] != self.channels:
            raise ValueError("BEV must have shape [B, channels, H, W]")
        if raster_grid.ndim != 4 or raster_grid.shape[:2] != bev.shape[:2]:
            raise ValueError("the SD raster grid must match the BEV batch and channel dimensions")
        batch, channels, height, width = bev.shape
        with torch.autocast(device_type=bev.device.type, enabled=False):
            query = bev.float().flatten(2).transpose(1, 2)
            refs = self.reference_points(height, width, bev.device).expand(batch, -1, -1, -1)
            values = raster_grid.float().flatten(2).transpose(1, 2)
            shapes = torch.tensor([raster_grid.shape[-2:]], device=bev.device, dtype=torch.long)
            query = self.attentions[0](query=self.query_norms[0](query), value=values, identity=query,
                                       reference_points=refs, spatial_shapes=shapes,
                                       level_start_index=torch.zeros(1, device=bev.device, dtype=torch.long))
            fused = query.transpose(1, 2).reshape(batch, channels, height, width)
        return fused.to(bev.dtype)


def sd_frame_to_ways(frame, batch_size: int, device) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
    """SD-map frame {polylines, categories[, valid_mask]} (stacked or per-sample lists) -> ways, road types."""
    ways, road_types = [], []
    for i in range(batch_size):
        poly = torch.as_tensor(frame["polylines"][i], device=device).float()
        cat = torch.as_tensor(frame["categories"][i], device=device)
        if "valid_mask" in frame:
            keep = torch.as_tensor(frame["valid_mask"][i], device=device).bool()
            poly, cat = poly[keep], cat[keep]
        ways.append(poly)
        road_types.append(cat.argmax(dim=-1))
    return ways, road_types


def sd_frame_route_flags(frame, batch_size: int, device) -> List[torch.Tensor]:
    """Per-point route flags B x (N_i, P) of the same frame, filtered by valid_mask like sd_frame_to_ways."""
    if "route_flag" not in frame:
        raise KeyError("the SD-map frame has no 'route_flag' key (rebuild the feature cache)")
    flags = []
    for i in range(batch_size):
        flag = torch.as_tensor(frame["route_flag"][i], device=device).float()
        if "valid_mask" in frame:
            flag = flag[torch.as_tensor(frame["valid_mask"][i], device=device).bool()]
        flags.append(flag)
    return flags


def augment_ways(ways: List[torch.Tensor], road_types: List[torch.Tensor], *, drop_rate: float,
                 offset_std: float, angle_std: float, routes: Optional[List[torch.Tensor]] = None):
    """Training augmentation: random way drop, one xy offset and one rotation per sample.

    routes (optional, B x (N_i, P)) keep their values and follow the way drop; they are returned as a third list only
    when given. Keep the order of the torch RNG draws (rand, randperm, randn, randn per sample): it fixes the stream.
    """
    out_ways, out_types, out_routes = [], [], []
    for i, (wy, rt) in enumerate(zip(ways, road_types)):
        ro = routes[i] if routes is not None else None
        if wy.shape[0] == 0:
            out_ways.append(wy)
            out_types.append(rt)
            out_routes.append(ro)
            continue
        if drop_rate > 0:
            n = wy.shape[0]
            keep_n = max(1, round(n * (1 - torch.rand(1).item() * drop_rate)))
            keep = torch.randperm(n, device=wy.device)[:keep_n].sort().values
            wy, rt = wy[keep], rt[keep]
            if ro is not None:
                ro = ro[keep]
        if offset_std > 0:
            wy = wy + (torch.randn(1, 1, 2, device=wy.device) * offset_std).clamp(-2 * offset_std, 2 * offset_std)
        if angle_std > 0:
            angle = (torch.randn(1, device=wy.device) * angle_std).clamp(-2 * angle_std, 2 * angle_std)
            angle = angle * (math.pi / 180.0)
            c, s = angle.cos(), angle.sin()
            wy = torch.cat([wy[..., 0:1] * c - wy[..., 1:2] * s, wy[..., 0:1] * s + wy[..., 1:2] * c], dim=-1)
        out_ways.append(wy)
        out_types.append(rt)
        out_routes.append(ro)
    if routes is not None:
        return out_ways, out_types, out_routes
    return out_ways, out_types
