import timm
import torch
import torch.nn as nn


class LogitScale(nn.Module):
    def __init__(self, init=1.0, learnable=True):
        super().__init__()
        self.logit_scale = nn.Parameter(torch.tensor(init)) if learnable else init
    def forward(self, x):
        return x / self.logit_scale.clamp(min=0.5, max=10.0)  # prevent scale from becoming too small

def make_norm(c):
    g = 32
    while c % g != 0 and g > 1:
        g //= 2
    return nn.GroupNorm(g, c)

class BEVSegmentationHead(nn.Module):
    def __init__(self, in_channels, num_classes, bev_height_res=448, bev_width_res=256):
        super().__init__()
        self.bev_height_res = bev_height_res
        self.bev_width_res  = bev_width_res

        self.classifier = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 1, bias=False),
            make_norm(in_channels),
            nn.GELU(),
            ResidualBlock(in_channels),
            ResidualBlock(in_channels),
        )

        def up2x(cin, cout):
            return nn.Sequential(
                nn.ConvTranspose2d(cin, cout, kernel_size=4, stride=2, padding=1, bias=False),
                make_norm(cout),
                nn.GELU(),
            )

        self.upsample = nn.Sequential(
            up2x(in_channels, 128),
            up2x(128, 64),
        )

        self.to_logits = nn.Conv2d(64, num_classes, 1, bias=True)
        self.logit_scale = LogitScale(init=2.0, learnable=True)

        self._init_weight()

    def forward(self, feature):
        x = feature["out"] if isinstance(feature, dict) else feature

        feat = self.classifier(x)            # (B,C,h,w)
        logits = self.upsample(feat)         # (B,64,4h,4w)

        logits = self.to_logits(logits)      # (B,num_classes,4h,4w)
        logits = self.logit_scale(logits)

        assert logits.shape[-2:] == (self.bev_height_res, self.bev_width_res)

        return logits

    def _init_weight(self):
        for m in self.classifier.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

        for m in self.upsample.modules():
            if isinstance(m, nn.ConvTranspose2d):
                nn.init.kaiming_normal_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

        nn.init.zeros_(self.to_logits.weight)
        nn.init.zeros_(self.to_logits.bias)


class ResidualBlock(nn.Module):
    def __init__(self, dim, norm="bn", drop_path=0.0):
        super().__init__()
        self.conv1 = nn.Conv2d(dim, dim, 3, padding=1, bias=False)
        self.norm1 = nn.BatchNorm2d(dim)
        self.act = nn.ReLU()
        self.conv2 = nn.Conv2d(dim, dim, 3, padding=1, bias=False)
        self.norm2 = nn.BatchNorm2d(dim)
        self.drop = timm.layers.DropPath(drop_path) if drop_path > 0 else nn.Identity()

    def forward(self, x):
        shortcut = x
        x = self.conv1(x)
        x = self.norm1(x)
        x = self.act(x)
        x = self.conv2(x)
        x = self.norm2(x)
        x = self.drop(x)
        return x + shortcut


def perception_projection(config, proj_out=None):
    if proj_out is not None:
        return nn.Sequential(
            nn.Conv2d(config.bev_features_channels, proj_out, kernel_size=1, bias=False),
            nn.GroupNorm(32, proj_out) if proj_out >= 128 else nn.LayerNorm([proj_out, 1, 1]),
            nn.GELU(),
        )
    else:
        return nn.Sequential(
            ResidualBlock(config.bev_features_channels),
            ResidualBlock(config.bev_features_channels),
            ResidualBlock(config.bev_features_channels),
            ResidualBlock(config.bev_features_channels),
        )
