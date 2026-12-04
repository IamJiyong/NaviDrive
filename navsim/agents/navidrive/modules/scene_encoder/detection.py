"""Scene Encoder 3D detection head (paper Sec. 3.2): DETR3D-style decoder with deformable cross-attention into
F_BEV, Group-DETR query groups in training."""
import warnings
import math
import torch
import torch.nn as nn

from mmcv.cnn.bricks.drop import build_dropout
from mmcv.cnn.bricks.transformer import build_positional_encoding, build_transformer_layer_sequence, TransformerLayerSequence, BaseTransformerLayer
from mmcv.ops.multi_scale_deform_attn import multi_scale_deformable_attn_pytorch
from mmengine.model import BaseModule, xavier_init, constant_init
from mmengine.registry import MODELS
from mmengine.utils import deprecated_api_warning


class DetectionTransformer(BaseModule):
    """BEV detection transformer: learned queries + deformable cross-attention into the BEV."""

    def __init__(
        self,
        decoder=None,
        embed_dims=256,
        positional_encoding=None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.decoder = build_transformer_layer_sequence(decoder)
        self.embed_dims = int(embed_dims)
        self.positional_encoding = build_positional_encoding(positional_encoding)

        self.init_layers()

    def init_layers(self):
        # initial ref points from learned query_pos
        self.reference_points = nn.Linear(self.embed_dims, 3)


    def forward(
        self,
        bev_embed,
        object_query_embed,
        reg_branches=None,
        cls_branches=None,
        **kwargs,
    ):
        bs = object_query_embed.size(0)
        dtype = bev_embed.dtype
        bev_h, bev_w = bev_embed.shape[-2:]
       
        bev_mask = torch.zeros((bs, bev_h, bev_w), device=bev_embed.device, dtype=dtype)
        bev_pos = self.positional_encoding(bev_mask).to(dtype)
        bev_embed = bev_embed + bev_pos
          
        spatial_shapes = torch.tensor([[bev_w, bev_h]], device=bev_embed.device)
        level_start_index = torch.tensor([0], device=bev_embed.device)
        feat_flatten = bev_embed.permute(0, 1, 3, 2).flatten(2).permute(2, 0, 1)

        query_pos, query = torch.split(object_query_embed, self.embed_dims, dim=2)

        reference_points = self.reference_points(query_pos).sigmoid()

        init_reference_out = reference_points

        query = query.permute(1, 0, 2)
        query_pos = query_pos.permute(1, 0, 2)

        inter_states, inter_references = self.decoder(
            query=query,
            key=None,
            value=feat_flatten,
            query_pos=query_pos,
            reference_points=reference_points,
            reg_branches=reg_branches,
            cls_branches=cls_branches,
            spatial_shapes=spatial_shapes,
            level_start_index=level_start_index,
            **kwargs,
        )

        return bev_embed, inter_states, init_reference_out, inter_references




def inverse_sigmoid(x, eps=1e-5):
    """log(x / (1 - x)) with both terms clamped to >= eps."""
    x = x.clamp(min=0, max=1)
    x1 = x.clamp(min=eps)
    x2 = (1 - x).clamp(min=eps)
    return torch.log(x1 / x2)


@MODELS.register_module()
class DetectionTransformerDecoder(TransformerLayerSequence):
    """DETR3D-style decoder: after each layer reg_branches[lid] refines the [0,1] reference points (x, y and z from
    reg columns 0:2 and 6:7, in inverse-sigmoid space); the refined points are detached."""

    def __init__(self, *args, return_intermediate=False, **kwargs):
        super(DetectionTransformerDecoder, self).__init__(*args, **kwargs)
        self.return_intermediate = return_intermediate

    def forward(self,
                query,
                *args,
                reference_points=None,
                reg_branches=None,
                key_padding_mask=None,
                **kwargs):
        """query (num_query, bs, embed_dims); reference_points (bs, num_query, 3) in [0,1].
        Returns (queries, reference points), stacked over the layers when return_intermediate."""
        output = query
        intermediate = []
        intermediate_reference_points = []
        for lid, layer in enumerate(self.layers):

            reference_points_input = reference_points[..., :2].unsqueeze(
                2)  # BS NUM_QUERY NUM_LEVEL 2
            output = layer(
                output,
                *args,
                reference_points=reference_points_input,
                key_padding_mask=key_padding_mask,
                **kwargs)
            output = output.permute(1, 0, 2)

            if reg_branches is not None:
                tmp = reg_branches[lid](output)

                new_reference_points = torch.zeros_like(reference_points)
                new_reference_points[..., :2] = tmp[..., :2] + inverse_sigmoid(reference_points[..., :2])
                if new_reference_points.shape[-1]==3:
                    new_reference_points[..., 2:3] = tmp[..., 6:7] + inverse_sigmoid(reference_points[..., 2:3])
                new_reference_points = new_reference_points.sigmoid()
                reference_points = new_reference_points.detach()

            output = output.permute(1, 0, 2)
            if self.return_intermediate:
                intermediate.append(output)
                intermediate_reference_points.append(reference_points)

        if self.return_intermediate:
            return torch.stack(intermediate), torch.stack(
                intermediate_reference_points)

        return output, reference_points


@MODELS.register_module()
class DetrTransformerDecoderLayer(BaseTransformerLayer):
    """DETR decoder layer: self_attn, norm, cross_attn, norm, ffn, norm (attn_cfgs in that order)."""

    def __init__(self,
                 attn_cfgs,
                 feedforward_channels,
                 ffn_dropout=0.0,
                 operation_order=None,
                 act_cfg=dict(type='ReLU', inplace=True),
                 norm_cfg=dict(type='LN'),
                 ffn_num_fcs=2,
                 **kwargs):
        super(DetrTransformerDecoderLayer, self).__init__(
            attn_cfgs=attn_cfgs,
            feedforward_channels=feedforward_channels,
            ffn_dropout=ffn_dropout,
            operation_order=operation_order,
            act_cfg=act_cfg,
            norm_cfg=norm_cfg,
            ffn_num_fcs=ffn_num_fcs,
            **kwargs)
        assert len(operation_order) == 6
        assert set(operation_order) == set(
            ['self_attn', 'norm', 'cross_attn', 'ffn'])
        
    def forward(self,
                query,
                key=None,
                value=None,
                query_pos=None,
                key_pos=None,
                attn_mask=None,
                key_padding_mask=None,
                **kwargs):
        """attn_mask applies to self_attn only; cross_attn gets no mask."""
        if attn_mask is not None:
            attn_masks = [attn_mask, None]
        else:
            attn_masks = [None, None]

        return super().forward(
            query=query,
            key=key,
            value=value,
            query_pos=query_pos,
            key_pos=key_pos,
            attn_masks=attn_masks,
            key_padding_mask=key_padding_mask,
            **kwargs
        )




@MODELS.register_module()
class LearnedPositionalEncoding(BaseModule):
    """Learned column / row embeddings (num_feats each), concatenated into a (bs, 2*num_feats, h, w) position map."""

    def __init__(self,
                 num_feats,
                 row_num_embed=50,
                 col_num_embed=50,
                 init_cfg=dict(type='Uniform', layer='Embedding')):
        super(LearnedPositionalEncoding, self).__init__(init_cfg)
        self.row_embed = nn.Embedding(row_num_embed, num_feats)
        self.col_embed = nn.Embedding(col_num_embed, num_feats)
        self.num_feats = num_feats
        self.row_num_embed = row_num_embed
        self.col_num_embed = col_num_embed

    def forward(self, mask):
        """mask (bs, h, w): only its shape is used."""
        h, w = mask.shape[-2:]
        x = torch.arange(w, device=mask.device)
        y = torch.arange(h, device=mask.device)
        x_embed = self.col_embed(x)
        y_embed = self.row_embed(y)
        pos = torch.cat(
            (x_embed.unsqueeze(0).repeat(h, 1, 1), y_embed.unsqueeze(1).repeat(
                1, w, 1)),
            dim=-1).permute(2, 0,
                            1).unsqueeze(0).repeat(mask.shape[0], 1, 1, 1)
        return pos


    def __repr__(self):
        repr_str = self.__class__.__name__
        repr_str += f'(num_feats={self.num_feats}, '
        repr_str += f'row_num_embed={self.row_num_embed}, '
        repr_str += f'col_num_embed={self.col_num_embed})'
        return repr_str

@MODELS.register_module()
class CustomMSDeformableAttention_v2(BaseModule):
    """Multi-scale deformable attention (Deformable DETR, https://arxiv.org/abs/2010.04159) with the pure-PyTorch
    sampling op; output = identity + dropout(attention). batch_first selects (batch, n, embed_dims) over
    (n, batch, embed_dims)."""

    def __init__(self,
                 embed_dims=256,
                 num_heads=8,
                 num_levels=4,
                 num_points=4,
                 im2col_step=1,
                 dropout=0.1,
                 batch_first=False,
                 norm_cfg=None,
                 init_cfg=None):
        super().__init__(init_cfg)
        if embed_dims % num_heads != 0:
            raise ValueError(f'embed_dims must be divisible by num_heads, '
                             f'but got {embed_dims} and {num_heads}')
        dim_per_head = embed_dims // num_heads
        self.norm_cfg = norm_cfg
        self.dropout = nn.Dropout(dropout)
        self.batch_first = batch_first

        def _is_power_of_2(n):
            if (not isinstance(n, int)) or (n < 0):
                raise ValueError(
                    'invalid input for _is_power_of_2: {} (type: {})'.format(
                        n, type(n)))
            return (n & (n - 1) == 0) and n != 0

        if not _is_power_of_2(dim_per_head):
            warnings.warn(
                "You'd better set embed_dims in "
                'MultiScaleDeformAttention to make '
                'the dimension of each attention head a power of 2 '
                'which is more efficient in our CUDA implementation.')

        self.im2col_step = im2col_step
        self.embed_dims = embed_dims
        self.num_levels = num_levels
        self.num_heads = num_heads
        self.num_points = num_points
        self.sampling_offsets = nn.Linear(
            embed_dims, num_heads * num_levels * num_points * 2)
        self.attention_weights = nn.Linear(embed_dims,
                                           num_heads * num_levels * num_points)
        self.value_proj = nn.Linear(embed_dims, embed_dims)
        self.output_proj = nn.Linear(embed_dims, embed_dims)
        self.init_weights()

    def init_weights(self):
        """Default initialization for Parameters of Module."""
        constant_init(self.sampling_offsets, 0.)
        thetas = torch.arange(
            self.num_heads,
            dtype=torch.float32) * (2.0 * math.pi / self.num_heads)
        grid_init = torch.stack([thetas.cos(), thetas.sin()], -1)
        grid_init = (grid_init /
                     grid_init.abs().max(-1, keepdim=True)[0]).view(
            self.num_heads, 1, 1,
            2).repeat(1, self.num_levels, self.num_points, 1)
        for i in range(self.num_points):
            grid_init[:, :, i, :] *= i + 1

        self.sampling_offsets.bias.data = grid_init.view(-1)
        constant_init(self.attention_weights, val=0., bias=0.)
        xavier_init(self.value_proj, distribution='uniform', bias=0.)
        xavier_init(self.output_proj, distribution='uniform', bias=0.)
        self._is_init = True

    def forward(self,
                query,
                key=None,
                value=None,
                identity=None,
                query_pos=None,
                key_padding_mask=None,
                reference_points=None,
                spatial_shapes=None,
                level_start_index=None,
                flag='decoder',
                **kwargs):
        """query (num_query, bs, C), value (num_key, bs, C) (batch first if batch_first); key is unused.
        reference_points (bs, num_query, num_levels, 2) in [0,1], or (..., 4) boxes (x, y, w, h);
        spatial_shapes (num_levels, 2) as (h, w); key_padding_mask (bs, num_key) zeroes those values.
        Returns the same layout as query."""
        if value is None:
            value = query

        if identity is None:
            identity = query
        if query_pos is not None:
            query = query + query_pos
        if not self.batch_first:
            # change to (bs, num_query ,embed_dims)
            query = query.permute(1, 0, 2)
            value = value.permute(1, 0, 2)

        bs, num_query, _ = query.shape
        bs, num_value, _ = value.shape
        assert (spatial_shapes[:, 0] * spatial_shapes[:, 1]).sum() == num_value

        value = self.value_proj(value)
        if key_padding_mask is not None:
            value = value.masked_fill(key_padding_mask[..., None], 0.0)
        value = value.view(bs, num_value, self.num_heads, -1)

        sampling_offsets = self.sampling_offsets(query).view(
            bs, num_query, self.num_heads, self.num_levels, self.num_points, 2)
        attention_weights = self.attention_weights(query).view(
            bs, num_query, self.num_heads, self.num_levels * self.num_points)
        attention_weights = attention_weights.softmax(-1)

        attention_weights = attention_weights.view(bs, num_query,
                                                   self.num_heads,
                                                   self.num_levels,
                                                   self.num_points)
        if reference_points.shape[-1] == 2:
            offset_normalizer = torch.stack(
                [spatial_shapes[..., 1], spatial_shapes[..., 0]], -1)
            sampling_locations = reference_points[:, :, None, :, None, :] \
                + sampling_offsets \
                / offset_normalizer[None, None, None, :, None, :]
        elif reference_points.shape[-1] == 4:
            sampling_locations = reference_points[:, :, None, :, None, :2] \
                + sampling_offsets / self.num_points \
                * reference_points[:, :, None, :, None, 2:] \
                * 0.5
        else:
            raise ValueError(
                f'Last dim of reference_points must be'
                f' 2 or 4, but get {reference_points.shape[-1]} instead.')

        output = multi_scale_deformable_attn_pytorch(
                value, spatial_shapes, sampling_locations, attention_weights)
        output = self.output_proj(output)

        if not self.batch_first:
            # (num_query, bs ,embed_dims)
            output = output.permute(1, 0, 2)

        return self.dropout(output) + identity

@MODELS.register_module()
class GroupMultiheadAttention(BaseModule):
    """nn.MultiheadAttention with identity connection and positional encodings (Group-DETR self-attention).

    Training: the queries are split into `group` equal groups that attend only within their own group.
    Eval: plain self-attention over the given queries.
    """

    def __init__(self,
                 embed_dims,
                 num_heads,
                 attn_drop=0.,
                 proj_drop=0.,
                 group=1,
                 dropout_layer=dict(type='Dropout', drop_prob=0.),
                 init_cfg=None,
                 batch_first=False,
                 **kwargs):
        super().__init__(init_cfg)
        if 'dropout' in kwargs:
            warnings.warn(
                'The arguments `dropout` in MultiheadAttention '
                'has been deprecated, now you can separately '
                'set `attn_drop`(float), proj_drop(float), '
                'and `dropout_layer`(dict) ', DeprecationWarning)
            attn_drop = kwargs['dropout']
            dropout_layer['drop_prob'] = kwargs.pop('dropout')

        self.embed_dims = embed_dims
        self.num_heads = num_heads
        self.group = group
        self.batch_first = batch_first

        self.attn = nn.MultiheadAttention(embed_dims, num_heads, attn_drop, **kwargs)

        self.proj_drop = nn.Dropout(proj_drop)
        self.dropout_layer = build_dropout(dropout_layer) if dropout_layer else nn.Identity()

    @deprecated_api_warning({'residual': 'identity'}, cls_name='MultiheadAttention')
    def forward(self,
                query,
                key=None,
                value=None,
                identity=None,
                query_pos=None,
                key_pos=None,
                attn_mask=None,
                key_padding_mask=None,
                **kwargs):
        """query / key / value (num, bs, C) (batch first if batch_first); key defaults to query, value to key,
        identity to query, key_pos to query_pos when the shapes match. Returns the layout of query."""

        if key is None:
            key = query
        if value is None:
            value = key
        if identity is None:
            identity = query
        if key_pos is None:
            if query_pos is not None:
                # use query_pos if key_pos is not available
                if query_pos.shape == key.shape:
                    key_pos = query_pos
                else:
                    warnings.warn(f'position encodiong of key is'
                                  f'missing in {self.__class__.__name__}.')
        if query_pos is not None:
            query = query + query_pos
        if key_pos is not None:
            key = key + key_pos

        # nn.MultiheadAttention here is (num_query, batch, embed_dims)
        if self.batch_first:
            query = query.transpose(0, 1)
            key = key.transpose(0, 1)
            value = value.transpose(0, 1)

        num_queries = query.shape[0]

        bs = query.shape[1]

        if self.training:
            group_queries = torch.cat(query.split(num_queries // self.group, dim=0), dim=1)
            group_keys = torch.cat(key.split(num_queries // self.group, dim=0), dim=1)
            group_values = torch.cat(value.split(num_queries // self.group, dim=0), dim=1)
            out = self.attn(query=group_queries, key=group_keys, value=group_values, attn_mask=attn_mask, key_padding_mask=key_padding_mask)[0]

        else:
            out = self.attn(query=query, key=key, value=value, attn_mask=attn_mask, key_padding_mask=key_padding_mask)[0]

        if self.training:
            if self.group!=1:
                out = torch.cat(out.split(bs, dim=1), dim=0)

        if self.batch_first:
            out = out.transpose(0, 1)

        return identity + self.dropout_layer(self.proj_drop(out))


def decode_xyz_only(q_feat, reference, cls_head, reg_head, grid_cfg, det_box_size_log=False):
    """Box decode: the reg head offsets x, y (cols 0:2) and z (col 6) of the reference in inverse-sigmoid space.
    Returns cls (B,T,1), the states (B,T,K) with x, y, z in metres, and the states with x, y, z still in [0,1]."""
    ref_inv = inverse_sigmoid(reference.float())   # fp32: fp16-safe under autocast
    outputs_class = cls_head(q_feat)              # (B, T, 1)
    tmp = reg_head(q_feat).clone()                # (B, T, K)

    tmp[..., 0:2] += ref_inv[..., 0:2]
    tmp[..., 0:2]  = tmp[..., 0:2].sigmoid()

    # update z
    tmp[..., 6:7] += ref_inv[..., 2:3]
    tmp[..., 6:7] = tmp[..., 6:7].sigmoid()

    output_coord_sigmoid = tmp.clone()
    x0, x1, _ = grid_cfg['x']; y0, y1, _ = grid_cfg['y']; z0, z1, _ = grid_cfg['z']

    tmp[..., 0:1] = tmp[..., 0:1] * (x1 - x0) + x0
    tmp[..., 1:2] = tmp[..., 1:2] * (y1 - y0) + y0

    tmp[..., 6:7] = tmp[..., 6:7] * (z1 - z0) + z0

    if det_box_size_log:
        tmp[..., 4:5] = tmp[..., 4:5].exp()
        tmp[..., 5:6] = tmp[..., 5:6].exp()

        tmp[..., 7:8] = tmp[..., 7:8].exp()

    return outputs_class, tmp, output_coord_sigmoid
