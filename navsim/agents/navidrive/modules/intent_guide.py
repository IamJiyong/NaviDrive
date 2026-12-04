"""IntentGuide: predicts the navigation meta-action from the SD route and the BEV features (paper Sec. 3.3).

A learned meta-action query is updated by IntentGuideLayers and an MLP head gives the logits of the 5 meta-actions.
Class index: 0 LK (lane keeping), 1 LT (left turn), 2 RT (right turn), 3 LLC (left lane change), 4 RLC (right lane
change).
Each IntentGuideLayer runs, in operation_order:
  route_cross_attn  route segment tokens (own RouteSegmentEncoder)
  scene_cross_attn  the fused BEV (B,C,h,w); a [0,1] BEV-cell sine PE is added to the keys (not the values)
Every layer has its own head: the loss is summed over the layers, eval uses the last one.
"""
import torch
import torch.nn as nn
from mmcv.cnn.bricks.transformer import BaseTransformerLayer, build_transformer_layer_sequence
from mmengine.model import BaseModule
from mmengine.registry import MODELS

from navsim.agents.navidrive.modules.blocks import linear_relu_ln, gen_sineembed_for_position
from navsim.agents.navidrive.modules.route_encoder import RouteSegmentEncoder

NUM_META_ACTIONS = 5
META_ACTION_NAMES = ("LK", "LT", "RT", "LLC", "RLC")
# lateral order (LT 0, LLC 1, LK 2, RLC 3, RT 4) of each class: the paper's levels (-2..2) + 2
META_ACTION_LEVEL = (2, 0, 4, 1, 3)


# custom op names are built as mmcv 'cross_attn' and renamed back
_CROSS_OPS = ("route_cross_attn", "scene_cross_attn")


@MODELS.register_module()
class IntentGuideLayer(BaseTransformerLayer):
    """attn_cfgs follow the order of route_cross_attn / scene_cross_attn in operation_order."""

    def __init__(self, attn_cfgs, feedforward_channels, operation_order, ffn_dropout=0.0, **kwargs):
        ffn_cfgs = dict(type='FFN', feedforward_channels=feedforward_channels, num_fcs=2,
                        ffn_drop=ffn_dropout, act_cfg=dict(type='ReLU', inplace=True))
        super().__init__(attn_cfgs=attn_cfgs, ffn_cfgs=ffn_cfgs,
                         operation_order=['cross_attn' if op in _CROSS_OPS else op for op in operation_order],
                         **kwargs)
        assert not self.pre_norm and not self.batch_first, "IntentGuideLayer is post-norm, [N,B,D]"
        for attn, op in zip(self.attentions, [op for op in operation_order if op in _CROSS_OPS]):
            attn.operation_name = op
        self.operation_order = list(operation_order)

    def forward(self, query, route_tokens, route_valid, scene, scene_pos=None):
        # query [1,B,D]; route_tokens [S,B,D] + route_valid [B,S]; scene [N,B,D], scene_pos [N,1,D]
        attn_index = norm_index = ffn_index = 0
        for op in self.operation_order:
            if op == 'route_cross_attn':
                query = self.attentions[attn_index](query, route_tokens, route_tokens,
                                                    key_padding_mask=~route_valid)
                attn_index += 1
            elif op == 'scene_cross_attn':
                query = self.attentions[attn_index](query, scene, scene, key_pos=scene_pos)
                attn_index += 1
            elif op == 'norm':
                query = self.norms[norm_index](query)
                norm_index += 1
            elif op == 'ffn':
                query = self.ffns[ffn_index](query)
                ffn_index += 1
        return query


class IntentGuide(BaseModule):
    """scene (B,C,h,w) + route (B,P,5)/(B,P) -> (L,B,K) logits (K = 5 meta-actions), one per decoder
    layer (each its own head)."""

    def __init__(self, config, init_cfg=None):
        super().__init__(init_cfg)
        self.decoder = build_transformer_layer_sequence(config.intent_guide_decoder)
        dim = self.decoder.embed_dims
        self.num_classes = NUM_META_ACTIONS
        self.query = nn.Embedding(1, dim)
        self.route_encoder = RouteSegmentEncoder(dim, config.route_num_points)
        self.heads = nn.ModuleList([
            nn.Sequential(*linear_relu_ln(dim, 1, 1), nn.Linear(dim, self.num_classes))
            for _ in self.decoder.layers])

    def forward(self, scene_tokens, route, route_mask):
        B, C, h, w = scene_tokens.shape
        assert C == self.decoder.embed_dims, f"scene_token_dim {C} != intent_guide_decoder embed_dims {self.decoder.embed_dims}"
        scene = scene_tokens.flatten(2).permute(2, 0, 1)                                     # [h*w,B,C], h-outer
        dev = scene_tokens.device
        xs = (torch.arange(h, device=dev, dtype=torch.float32) + 0.5) / float(h)             # H-axis -> x
        ys = (torch.arange(w, device=dev, dtype=torch.float32) + 0.5) / float(w)             # W-axis -> y
        gx, gy = torch.meshgrid(xs, ys, indexing="ij")
        scene_xy = torch.stack([gx, gy], dim=-1).reshape(h * w, 2)
        scene_pos = gen_sineembed_for_position(scene_xy, hidden_dim=C)[:, None].to(scene.dtype)  # [h*w,1,C]
        tok, route_valid = self.route_encoder(route, route_mask)
        route_tokens = tok.permute(1, 0, 2)                                                  # [S,B,C]
        query = self.query.weight[:, None].expand(-1, B, -1)                                 # [1,B,C]
        logits = []
        for layer, head in zip(self.decoder.layers, self.heads):
            query = layer(query, route_tokens, route_valid, scene, scene_pos)
            logits.append(head(query).permute(1, 0, 2).reshape(B, self.num_classes))         # [1,B,K] -> [B,K]
        return torch.stack(logits)                                                           # [L,B,K]
