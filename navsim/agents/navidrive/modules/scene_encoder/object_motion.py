import torch
import torch.nn as nn

from navsim.agents.navidrive.modules.blocks import gen_sineembed_for_position


class ObjectMotionHead(nn.Module):
    """Per-agent motion head with global context: the detection query (sine PE of its [0,1] BEV box
    center) cross-attends the scene tokens (sine PE of their grid-cell centers), then M separate reg
    MLPs — one trajectory each — plus a mode-cls head. Anchor-free (pred-based WTA); the refined
    query feeds SWNet as instance_query."""

    def __init__(self, dim, num_heads, ffn_dim, num_modes, num_pose, dropout=0.0):
        super().__init__()
        self.dim = int(dim)
        self.num_modes = int(num_modes)
        self.num_pose = int(num_pose)
        self.scene_proj = nn.Linear(self.dim, self.dim)
        self.cross_attn = nn.MultiheadAttention(self.dim, int(num_heads), dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(self.dim)
        self.norm2 = nn.LayerNorm(self.dim)
        self.ffn = nn.Sequential(
            nn.Linear(self.dim, int(ffn_dim)),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(int(ffn_dim), self.dim),
        )
        self.reg = nn.ModuleList([
            nn.Sequential(nn.Linear(self.dim, self.dim), nn.ReLU(inplace=True),
                          nn.Linear(self.dim, self.num_pose * 3))
            for _ in range(self.num_modes)
        ])
        self.cls = nn.Sequential(nn.Linear(self.dim, self.dim), nn.ReLU(inplace=True),
                                 nn.Linear(self.dim, self.num_modes))

    def forward(self, motion_query, query_xy01, scene_tokens):
        # motion_query / query_xy01 are detached by the caller
        B, C, h, w = scene_tokens.shape
        scene = self.scene_proj(scene_tokens.flatten(2).permute(0, 2, 1))                 # (B, h*w, C)
        dev = scene_tokens.device
        xs = (torch.arange(h, device=dev, dtype=torch.float32) + 0.5) / float(h)          # H-axis -> x
        ys = (torch.arange(w, device=dev, dtype=torch.float32) + 0.5) / float(w)          # W-axis -> y
        gx, gy = torch.meshgrid(xs, ys, indexing="ij")                                    # (h, w)
        scene_xy = torch.stack([gx, gy], dim=-1).reshape(h * w, 2)                        # (h*w, 2) [x,y], h-outer
        scene_pos = gen_sineembed_for_position(scene_xy, hidden_dim=self.dim).unsqueeze(0)  # (1, h*w, C)
        q_pos = gen_sineembed_for_position(query_xy01.float(), hidden_dim=self.dim)        # (B, N, C)
        q = motion_query + q_pos.to(motion_query.dtype)
        k = scene + scene_pos.to(scene.dtype)
        attn = self.cross_attn(q, k, scene, need_weights=False)[0]                         # (B, N, C)
        x = self.norm1(motion_query + attn)
        x = self.norm2(x + self.ffn(x))
        traj = torch.stack([head(x) for head in self.reg], dim=2).view(
            B, -1, self.num_modes, self.num_pose, 3)                                       # (B, N, M, pose, 3)
        score = self.cls(x)                                                                # (B, N, M)
        return traj, score, x                                                              # + refined query (B, N, C)


class ObjectMotionSceneRefiner(nn.Module):
    """Self-attention blocks over the scene tokens (same [0,1] BEV sine PE as ObjectMotionHead), run once per forward;
    the refined (B,C,h,w) tokens feed every detection-layer motion head. The input is not detached, so the motion
    losses also train the temporal fusion."""

    def __init__(self, dim, num_heads, ffn_dim, num_layers, dropout=0.0):
        super().__init__()
        self.dim = int(dim)
        self.layers = nn.ModuleList()
        for _ in range(int(num_layers)):
            self.layers.append(nn.ModuleDict({
                "attn": nn.MultiheadAttention(self.dim, int(num_heads), dropout=dropout, batch_first=True),
                "norm1": nn.LayerNorm(self.dim),
                "norm2": nn.LayerNorm(self.dim),
                "ffn": nn.Sequential(
                    nn.Linear(self.dim, int(ffn_dim)),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(int(ffn_dim), self.dim),
                ),
            }))

    def forward(self, scene_tokens):
        # scene_tokens: (B, C, h, w) -> refined (B, C, h, w)
        B, C, h, w = scene_tokens.shape
        x = scene_tokens.flatten(2).permute(0, 2, 1)                                       # (B, h*w, C)
        dev = scene_tokens.device
        xs = (torch.arange(h, device=dev, dtype=torch.float32) + 0.5) / float(h)           # H-axis -> x
        ys = (torch.arange(w, device=dev, dtype=torch.float32) + 0.5) / float(w)           # W-axis -> y
        gx, gy = torch.meshgrid(xs, ys, indexing="ij")
        scene_xy = torch.stack([gx, gy], dim=-1).reshape(h * w, 2)                          # (h*w, 2) [x,y], h-outer
        pos = gen_sineembed_for_position(scene_xy, hidden_dim=self.dim).unsqueeze(0).to(x.dtype)  # (1, h*w, C)
        for blk in self.layers:
            q = k = x + pos
            attn = blk["attn"](q, k, x, need_weights=False)[0]
            x = blk["norm1"](x + attn)
            x = blk["norm2"](x + blk["ffn"](x))
        return x.permute(0, 2, 1).reshape(B, C, h, w)                                       # (B, C, h, w)
