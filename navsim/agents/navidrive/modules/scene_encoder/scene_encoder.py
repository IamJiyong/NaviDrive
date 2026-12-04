"""Scene Encoder up to the fused BEV feature map F_BEV (paper Sec. 3.2).

Image backbone (DINOv3 ViT + simple feature pyramid) -> SimpleBEV lifting per frame -> SD-map cross-attention on the
current frame (passed in as current_bev_transform; its modules live on NaviDriveModel) -> temporal fusion over the
input window -> BEV ResNet / FPN. The perception heads on F_BEV are built by NaviDriveModel.
"""
import math
import timm
import torch
import torch.nn.functional as F
from torch import nn

from navsim.agents.navidrive.navidrive_config import NaviDriveConfig
from navsim.agents.navidrive.modules.scene_encoder.bev_backbone import CustomResNet, SECONDFPN
from navsim.agents.navidrive.modules.scene_encoder.simplebev import SimpleBEVEncoder
from navsim.agents.navidrive.modules.scene_encoder.temporal_fusion import TemporalFusion



def _gn(channels: int) -> nn.GroupNorm:
    for groups in (32, 16, 8, 4, 2, 1):
        if channels % groups == 0:
            return nn.GroupNorm(groups, channels)
    return nn.GroupNorm(1, channels)


class ImageBackbone(nn.Module):
    """DINOv3 ViT: images (B*N, 3, H, W) -> patch tokens (B*N, h*w, C) without the prefix tokens, and the patch
    grid (h, w). Runs under bf16 autocast on GPU."""

    def __init__(self, config: NaviDriveConfig, image_size):
        super().__init__()
        self.register_buffer("image_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("image_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)

        create_kwargs = dict(
            num_classes=0,
            img_size=tuple(image_size),
            dynamic_img_size=True,
            dynamic_img_pad=True,
        )
        vit_model = config.image_backbone_model
        self.vit = timm.create_model(
            vit_model,
            pretrained=bool(config.image_backbone_pretrained),
            **create_kwargs,
        )
        self.vit_dim = int(getattr(self.vit, "embed_dim"))

    def _amp_ctx(self, x):
        return torch.autocast(device_type=x.device.type, dtype=torch.bfloat16, enabled=x.is_cuda)

    def forward(self, images: torch.Tensor):
        x = images
        _, _, h, w = x.shape
        ph, pw = self.vit.patch_embed.patch_size
        grid_hw = (int(math.ceil(h / ph)), int(math.ceil(w / pw)))
        mean = self.image_mean.to(dtype=x.dtype, device=x.device)
        std = self.image_std.to(dtype=x.dtype, device=x.device)
        x = (x - mean) / std
        with self._amp_ctx(x):
            # forward_features handles DINOv3's prefix tokens (cls + 4 registers).
            tokens = self.vit.forward_features(x)
        prefix_len = int(getattr(self.vit, "num_prefix_tokens", 0))
        return tokens[:, prefix_len:], grid_hw


class ImageFeaturePyramid(nn.Module):
    """ViTDet-style simple feature pyramid on the ViT patch grid: ms_up upsampled levels, the grid, ms_down
    downsampled levels (finest first)."""

    def __init__(self, in_channels: int, out_channels: int, ms_up: int = 1, ms_down: int = 2):
        super().__init__()
        self.ms_up_convs = nn.ModuleList(
            [nn.ConvTranspose2d(in_channels, in_channels, 2, stride=2) for _ in range(int(ms_up))]
        )
        self.ms_down_convs = nn.ModuleList(
            [nn.Conv2d(in_channels, in_channels, 3, stride=2, padding=1) for _ in range(int(ms_down))]
        )
        num_levels = int(ms_up) + 1 + int(ms_down)
        self.proj = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1),
                _gn(out_channels),
                nn.GELU(),
            ) for _ in range(num_levels)
        ])

    def forward(self, tokens: torch.Tensor, grid_hw):
        gh, gw = grid_hw
        bn, _, c = tokens.shape
        dtype = self.proj[0][0].weight.dtype
        x = tokens.to(dtype).transpose(1, 2).reshape(bn, c, gh, gw).contiguous()
        ups, u = [], x
        for conv in self.ms_up_convs:
            u = conv(u)
            ups.append(u)
        maps = list(reversed(ups)) + [x]
        d = x
        for conv in self.ms_down_convs:
            d = conv(d)
            maps.append(d)
        return [proj(m) for proj, m in zip(self.proj, maps)]


class SceneEncoder(nn.Module):
    """Camera-only BEV backbone: DINOv3 ViT + feature pyramid -> SimpleBEV view transformer (per frame)
    -> RoPE scene-token temporal fusion over the input window -> BEV ResNet / FPN."""

    def __init__(self, config: NaviDriveConfig):
        super().__init__()
        self.config = config
        self.embed_dims = config.tf_d_model
        self.last_scene_tokens = None

        vt_dim = config.tf_d_model
        self.vt_dim = vt_dim
        # the view transformer reads the sampled image feature at width vt_dim: the pyramid must output vt_dim
        feat_dim = vt_dim
        target_wh = tuple(config.image_input_size)
        self.image_backbone = ImageBackbone(
            config, image_size=(int(target_wh[1]), int(target_wh[0])))

        # view-transformer output (vt_dim) -> bev_decoder_blocks[-1] (= embed_dims)
        self.bev_decoder = BEVDecoder(
            dim=vt_dim,
            blocks=self.config.bev_decoder_blocks,
            residual=True,
            factor=2,
            upsample_scale=self.config.bev_decoder_upsample_scale,
        )

        self.bev_embedding = nn.Embedding(config.bev_w * config.bev_h, self.embed_dims)

        self.bev_backbone = CustomResNet(
            numC_input=self.config.bev_backbone_input_dim,
            num_channels=self.config.bev_backbone_output_dim
        )
        self.bev_neck = SECONDFPN(
            in_channels = self.config.bev_neck_in_channels,
            upsample_strides = self.config.bev_neck_upsample_strides,
            out_channels = self.config.bev_neck_out_channels,
        )
        self.bev_downsample = nn.Conv2d(sum(self.config.bev_neck_out_channels), 256, 3, 1, 1)

        self.temporal_fusion = TemporalFusion(self.embed_dims, config)

        self.image_pyramid = ImageFeaturePyramid(
            self.image_backbone.vit_dim,
            feat_dim,
            ms_up=config.image_pyramid_up_levels,
            ms_down=config.image_pyramid_down_levels,
        )
        self.view_transformer = SimpleBEVEncoder(
            feat_dim=feat_dim,
            dim=vt_dim,
            backbone_output_shapes=config.backbone_output_shapes,
            bev_height=config.bev_w,   # bev_height = x-axis = bev_w
            bev_width=config.bev_h,    # bev_width = y-axis = bev_h
            pc_range=config.pc_range,
            image_size=(target_wh[1], target_wh[0]),
            heads=config.view_transformer_num_heads,
            dim_head=config.view_transformer_head_dim,
            topk=config.view_transformer_topk_cams,
            num_z=config.view_transformer_num_z,
            num_layers=config.view_transformer_num_layers,
            window_size=config.view_transformer_window_size,
        )

    def _compute_relative_pose(self, p1, p2):
        dx_global = p2[:, 0] - p1[:, 0]
        dy_global = p2[:, 1] - p1[:, 1]
        dtheta = p2[:, 2] - p1[:, 2]

        cos_theta = torch.cos(p1[:, 2])
        sin_theta = torch.sin(p1[:, 2])

        dx_local = cos_theta * dx_global + sin_theta * dy_global
        dy_local = -sin_theta * dx_global + cos_theta * dy_global
        
        pose = torch.stack([dx_local, dy_local, dtheta], dim=1)
        return pose

    def pose_to_3x3_transform(self, xy_yaw: torch.Tensor) -> torch.Tensor:
        x, y, yaw = xy_yaw[..., 0], xy_yaw[..., 1], xy_yaw[..., 2]
        cos_yaw, sin_yaw = torch.cos(yaw), torch.sin(yaw)
        zeros, ones = torch.zeros_like(x), torch.ones_like(x)

        row1 = torch.stack([cos_yaw, -sin_yaw, x], dim=-1)
        row2 = torch.stack([sin_yaw, cos_yaw, y], dim=-1)
        row3 = torch.stack([zeros, zeros, ones], dim=-1)
        return torch.stack([row1, row2, row3], dim=-2)

    def forward(self, image, img_metas, current_bev_transform):
        """image: (B, T, N, C, H, W) input window, current frame last. current_bev_transform: BEV -> BEV
        (the SD-map cross-attention), applied to the current frame's BEV before the temporal fusion."""
        past_bevs = []
        past_rel_poses = []

        B, T, N, C, imH, imW = image.shape
        for t in range(T):
            current_img_metas = {
                'extrinsics': img_metas['extrinsics'][:, t],
                'intrinsics': img_metas['intrinsics'][:, t],
            }

            # The final frame's features are handled outside the loop.
            if t == T - 1:
                img_feat = image[:, t]
                new_img_metas = current_img_metas
                break

            bev_embed = self.obtain_bev(image[:, t], current_img_metas)

            bev_embed = bev_embed.detach()

            pose_diff = self._compute_relative_pose(
                img_metas['ego_poses'][:, -1], # Current
                img_metas['ego_poses'][:, t],  # Past
            )
            # pose_to_3x3_transform(pose_diff) is past->current, so invert for current->past warping.
            transform_matrix = torch.linalg.inv(self.pose_to_3x3_transform(pose_diff))
            past_rel_poses.append(transform_matrix)
            past_bevs.append(bev_embed)

        bev_embed_current = self.obtain_bev(img_feat, new_img_metas)
        # SD-map cross-attention: current frame only; past frames enter the fusion unmodified.
        bev_embed_current = current_bev_transform(bev_embed_current)

        # the AdaLN conditions on the ego status [velocity(2), acceleration(2)] of every input frame
        status_feature = img_metas['status_feature']
        # past frames are warped into the current ego frame at 1 m, then tokenized
        bev_embed = self.temporal_fusion(
            bev_embed_current, past_bevs, past_rel_poses, status_feature)
        self.last_scene_tokens = self.temporal_fusion.last_current_tokens

        bev_embed = self.bev_backbone(bev_embed)
        bev_embed = self.bev_neck(bev_embed)[0]
        bev_embed = self.bev_downsample(bev_embed)

        return bev_embed

    def obtain_bev(self, image_features, img_metas):
        B, N, C, imH, imW = image_features.shape
        image_features = image_features.reshape(B * N, C, imH, imW)

        vit_tokens, vit_grid_hw = self.image_backbone(image_features)

        neck_feats = tuple(self.image_pyramid(vit_tokens, vit_grid_hw))
        idx = self.config.use_neck_feat_indices
        mlvl_feats = [
            neck_feats[i].view(B, N, *neck_feats[i].shape[1:]) for i in idx
        ]
        bev_queries = self.bev_embedding.weight.unsqueeze(0).repeat(B, 1, 1)  # (B, bev_w*bev_h, d)
        bev_queries = bev_queries.permute(0, 2, 1).reshape(
            B, self.vt_dim, self.config.bev_w, self.config.bev_h)
        vt_bev_embed = self.view_transformer(mlvl_feats, img_metas, bev_queries)
        bev_embed = self.bev_decoder(vt_bev_embed)
        return bev_embed


class BEVDecoderBlock(torch.nn.Module):
    def __init__(self, in_channels, out_channels, skip_dim, residual, factor, upsample_scale=2):
        super().__init__()
        dim = out_channels // factor
        if upsample_scale != 1:
            up_layer = nn.Upsample(scale_factor=upsample_scale, mode='bilinear', align_corners=True)
        else:
            up_layer = nn.Identity()
        self.conv = nn.Sequential(
            up_layer,
            nn.Conv2d(in_channels, dim, 3, padding=1, bias=False),
            nn.BatchNorm2d(dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim, out_channels, 1, padding=0, bias=False),
            nn.BatchNorm2d(out_channels))

        if residual:
            self.up = nn.Conv2d(skip_dim, out_channels, 1)
        else:
            self.up = None
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x, skip):
        x = self.conv(x)
        if self.up is not None:
            up = self.up(skip)
            up = F.interpolate(up, x.shape[-2:])
            x = x + up
        return self.relu(x)


class BEVDecoder(nn.Module):
    def __init__(self, dim, blocks, residual=True, factor=2, upsample_scale=2):
        super().__init__()
        layers = list()
        channels = dim
        for out_channels in blocks:
            layer = BEVDecoderBlock(channels, out_channels, dim, residual, factor, upsample_scale=upsample_scale)
            layers.append(layer)
            channels = out_channels
        self.layers = nn.Sequential(*layers)
        self.out_channels = channels

    def forward(self, x):
        y = x
        for layer in self.layers:
            y = layer(y, x)
        return y
