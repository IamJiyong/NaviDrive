import torch
import torch.nn as nn


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self,
                 inplanes,
                 planes,
                 stride=1,
                 dilation=1,
                 downsample=None,
                 ):
        super(BasicBlock, self).__init__()
        norm1 = nn.BatchNorm2d(planes)
        norm2 = nn.BatchNorm2d(planes)

        self.conv1 = nn.Conv2d(inplanes, planes, 3, stride=stride, padding=1, dilation=dilation, bias=False)
        self.norm1 = norm1
        
        self.conv2 = nn.Conv2d(planes, planes, 3, stride=1, padding=1, bias=False)
        self.norm2 = norm2

        self.relu1 = nn.ReLU()
        self.relu2 = nn.ReLU()
        self.downsample = downsample


    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.norm1(out)
        out = self.relu1(out)

        out = self.conv2(out)
        out = self.norm2(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out = out + identity

        out_ = self.relu2(out)

        return out_


class CustomResNet(nn.Module):

    def __init__(
            self,
            numC_input,
            num_layer=[2, 2, 2],
            num_channels=None,
            stride=[2, 2, 2],
            backbone_output_ids=None,
    ):
        super(CustomResNet, self).__init__()
        assert len(num_layer) == len(stride)
        num_channels = [numC_input*2**(i+1) for i in range(len(num_layer))] \
            if num_channels is None else num_channels
        self.backbone_output_ids = range(len(num_layer)) \
            if backbone_output_ids is None else backbone_output_ids
        layers = []
        curr_numC = numC_input
        for i in range(len(num_layer)):
            layer = [
                BasicBlock(
                    curr_numC,
                    num_channels[i],
                    stride=stride[i],
                    downsample=nn.Conv2d(curr_numC, num_channels[i], 3,
                                         stride[i], 1))
            ]
            curr_numC = num_channels[i]
            layer.extend([
                BasicBlock(curr_numC, curr_numC)
                for _ in range(num_layer[i] - 1)
            ])
            layers.append(nn.Sequential(*layer))
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        feats = []
        x_tmp = x
        for lid, layer in enumerate(self.layers):
            x_tmp = layer(x_tmp)
            if lid in self.backbone_output_ids:
                feats.append(x_tmp)
        return feats


class SECONDFPN(nn.Module):
    """SECOND FPN: each input level is upsampled by its stride (transposed conv + BN + ReLU), then concatenated."""

    def __init__(self,
                 in_channels=[128, 128, 256],
                 out_channels=[256, 256, 256],
                 upsample_strides=[1, 2, 4]):
        super(SECONDFPN, self).__init__()
        assert len(out_channels) == len(upsample_strides) == len(in_channels)
        self.in_channels = in_channels
        self.out_channels = out_channels

        deblocks = []
        for i, out_channel in enumerate(out_channels):
            upsample_layer = nn.ConvTranspose2d(
                in_channels=in_channels[i],
                out_channels=out_channel,
                kernel_size=upsample_strides[i],
                stride=upsample_strides[i]
            )

            deblock = nn.Sequential(upsample_layer,
                                    nn.BatchNorm2d(out_channel),
                                    nn.ReLU(inplace=True))
            deblocks.append(deblock)
        self.deblocks = nn.ModuleList(deblocks)


    def forward(self, x):
        """x: list of (N, C_i, H_i, W_i) maps -> [(N, sum(out_channels), H, W)]."""
        assert len(x) == len(self.in_channels)
        ups = [deblock(x[i]) for i, deblock in enumerate(self.deblocks)]

        if len(ups) > 1:
            out = torch.cat(ups, dim=1)
        else:
            out = ups[0]

        return [out]
