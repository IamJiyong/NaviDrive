"""SWNet (Sparse World Network): the decoder of every IntentExpert planning set and of the Safety Guardrail.

Each world (one per plan anchor) holds the plan query and one token per filtered agent. Every layer regresses the
plan trajectory and M trajectories per agent (M separate reg MLPs) plus a per-mode score; an agent token's RoPE
phase is the softmax(mode score)-weighted average of its M mode-path phases. Positions enter only through RoPE.

Query layout:
  plan_q     : [K, B, D]       K = num_plan_anchor worlds, B = batch
  motion_q_w : [A, K, B, D]    A = filtered agents, one token per agent per world
Refs:
  mode_ref_w : [B, K, A*M, P, 3]   M trajectories per agent (index a*M + m)
"""

import copy
from typing import List

import torch

from mmcv.cnn import build_norm_layer
from mmcv.cnn.bricks.transformer import TransformerLayerSequence
from mmengine.config import ConfigDict
from mmengine.model import BaseModule, ModuleList
from mmengine.registry import MODELS

from navsim.agents.navidrive.modules.rope_attention import (
    RoPEGlobalCrossAttention,
    RoPETrajSelfAttention,
)
from navsim.agents.navidrive.modules.route_encoder import RouteCrossAttention, RouteGatedCrossAttention


def build_network(cfg, default_args=None):
    return MODELS.build(cfg, default_args=default_args)

class SWNetLayerBase(BaseModule):
    def __init__(self,
                 attn_cfgs=None,
                 feedforward_channels=1024,
                 ffn_dropout=0.,
                 ffn_num_fcs=2,
                 operation_order=None,
                 norm_cfg=dict(type='LN'),
                 init_cfg=None,
                 batch_first=False):
        ffn_cfgs = dict(type='FFN', embed_dims=256, feedforward_channels=feedforward_channels, num_fcs=ffn_num_fcs,
                        ffn_drop=ffn_dropout, act_cfg=dict(type='ReLU', inplace=True))
        super().__init__(init_cfg)
        self.batch_first = batch_first

        num_attn = sum(operation_order.count(op) for op in ('self_attn', 'cross_attn', 'global_cross_attn',
                                                             'route_cross_attn'))
        if isinstance(attn_cfgs, dict):
            attn_cfgs = [copy.deepcopy(attn_cfgs) for _ in range(num_attn)]
        else:
            assert num_attn == len(attn_cfgs), f'The length ' \
                f'of attn_cfg {num_attn} is ' \
                f'not consistent with the number of attention' \
                f'in operation_order {operation_order}.'

        self.num_attn = num_attn
        self.operation_order = operation_order
        self.norm_cfg = norm_cfg
        self.pre_norm = operation_order[0] == 'norm'
        self.attentions = ModuleList()

        index = 0
        for operation_name in operation_order:
            if operation_name in ['self_attn', 'cross_attn', 'global_cross_attn', 'route_cross_attn']:
                if 'batch_first' in attn_cfgs[index]:
                    assert self.batch_first == attn_cfgs[index]['batch_first']
                else:
                    attn_cfgs[index]['batch_first'] = self.batch_first
                attention = build_network(attn_cfgs[index])
                # Some custom attentions used as `self_attn`
                # or `cross_attn` can have different behavior.
                attention.operation_name = operation_name
                self.attentions.append(attention)
                index += 1

        self.embed_dims = self.attentions[0].embed_dims

        self.ffns = ModuleList()
        num_ffns = operation_order.count('ffn')
        if isinstance(ffn_cfgs, dict):
            ffn_cfgs = ConfigDict(ffn_cfgs)
        if isinstance(ffn_cfgs, dict):
            ffn_cfgs = [copy.deepcopy(ffn_cfgs) for _ in range(num_ffns)]
        assert len(ffn_cfgs) == num_ffns
        for ffn_index in range(num_ffns):
            if 'embed_dims' not in ffn_cfgs[ffn_index]:
                ffn_cfgs[ffn_index]['embed_dims'] = self.embed_dims
            else:
                assert ffn_cfgs[ffn_index]['embed_dims'] == self.embed_dims
            self.ffns.append(
                build_network(ffn_cfgs[ffn_index],
                                          dict(type='FFN')))
        self.norms = ModuleList()
        num_norms = operation_order.count('norm')
        for _ in range(num_norms):
            self.norms.append(build_norm_layer(norm_cfg, self.embed_dims)[1])



@MODELS.register_module()
class SWNetLayer(SWNetLayerBase):
    """One SWNet layer over the [A agent tokens + plan] of every world.

    op-order roles:
      global_cross_attn : [A tokens + plan] attend patches   (RoPEGlobalCrossAttention)
      self_attn         : per-world [A tokens + plan] joint self-attn (RoPETrajSelfAttention)
      route_cross_attn  : plan token only attends the route segment tokens (RouteCrossAttention)
    """

    def __init__(
        self,
        attn_cfgs,
        feedforward_channels=1024,
        ffn_dropout=0.0,
        operation_order=None,
        norm_cfg=dict(type="LN"),
        ffn_num_fcs=2,
        embed_dims=256,
        num_frame=9,
        num_pose=9,
        **kwargs,
    ):
        super().__init__(
            attn_cfgs=attn_cfgs,
            feedforward_channels=feedforward_channels,
            ffn_dropout=ffn_dropout,
            operation_order=operation_order,
            norm_cfg=norm_cfg,
            ffn_num_fcs=ffn_num_fcs,
            **kwargs,
        )
        self.embed_dims = embed_dims
        self.num_frame = num_frame
        self.global_patch_attn = "global_cross_attn" in self.operation_order
        assert "cross_attn" not in self.operation_order, (
            "SWNetLayer has no single-path ref for the deformable cross_attn op")
        assert all(isinstance(a, (RoPEGlobalCrossAttention, RoPETrajSelfAttention, RouteCrossAttention,
                                  RouteGatedCrossAttention))
                   for a in self.attentions), (
            "SWNetLayer is RoPE-only: attn_cfgs must be "
            "RoPEGlobalCrossAttention / RoPETrajSelfAttention (+ RouteCrossAttention / RouteGatedCrossAttention)")

    def forward(
        self,
        plan_q,            # [K, B, D]
        motion_q_w,        # [A, K, B, D]
        plan_ref=None,     # [B, K, num_pose, 3]
        mode_ref_w=None,   # [B, K, A*M, num_pose, 3]
        motion_cls=None,   # [B, K, A, M]  weights mode phases -> agent-token phase
        M=None,
        patch_value=None,    # [HWp, B, D]  flattened pre-upsample scene-token patch tokens
        patch_coords=None,   # [HWp, 2]     patch-center coords (RoPE k phases)
        route_tokens=None,     # [S, B, D] route segment tokens
        route_seg_valid=None,  # [B, S] bool
        **kwargs,
    ):
        # --- shapes ---
        K, B, D = plan_q.shape
        A = motion_q_w.shape[0]
        N = A + 1
        KB = K * B
        P = plan_ref.shape[-2]

        # agent-token phase weights = softmax(motion_cls)
        w = torch.softmax(motion_cls, dim=-1)                                          # [B,K,A,M]

        # per-token RoPE coords, KB fold = k*B+b (matches the query fold below). agent slots
        # carry a mode-0 placeholder; their real phase = q_pts_multi + q_pts_mode_w mixture.
        mode_xy = mode_ref_w[..., :2].reshape(B, K, A, M, P, 2)
        q_pts_multi = mode_xy.permute(1, 0, 2, 3, 4, 5).contiguous().reshape(KB, A, M, P, 2)
        plan_xy = plan_ref[..., :2].permute(1, 0, 2, 3).contiguous().reshape(KB, 1, P, 2)
        q_pts_norm = torch.cat([q_pts_multi[:, :, 0], plan_xy], dim=1)                 # [KB,A+1,P,2]
        q_pts_mode_w = w.permute(1, 0, 2, 3).contiguous().reshape(KB, A, M)            # [KB,A,M]

        # joined query: [A agent tokens ++ plan] per world (agents first: the attentions mix the phases of the
        # first A tokens)
        query = torch.cat([motion_q_w, plan_q.unsqueeze(0)], dim=0).reshape(N, KB, D)

        attn_index = norm_index = ffn_index = 0
        for op in self.operation_order:
            if op == "self_attn":
                # per-world joint self-attn over [A tokens + plan], no key padding mask
                query = self.attentions[attn_index](
                    query, query, query, None, q_pts_norm=q_pts_norm,
                    q_pts_multi=q_pts_multi, q_pts_mode_w=q_pts_mode_w)
                attn_index += 1
            elif op == "global_cross_attn":
                HWp = patch_value.shape[0]
                assert patch_coords is not None and patch_coords.shape[0] == HWp, (
                    "RoPEGlobalCrossAttention needs one patch coord per K/V row")
                # K/V shared across the K worlds (kv_groups=K) instead of expanding it K times
                query = self.attentions[attn_index](
                    query, patch_value, patch_value, None, q_pts_norm=q_pts_norm, k_xy_norm=patch_coords,
                    q_pts_multi=q_pts_multi, q_pts_mode_w=q_pts_mode_w, kv_groups=K)
                attn_index += 1
            elif op == "route_cross_attn":
                # plan row only (index A); route K/V is per-sample, so unfold the k*B+b fold to [K,B,D]
                plan = self.attentions[attn_index](
                    query[A].reshape(K, B, D), route_tokens, route_tokens,
                    key_padding_mask=~route_seg_valid)
                query = torch.cat([query[:A], plan.reshape(1, KB, D)], dim=0)
                attn_index += 1
            elif op == "norm":
                query = self.norms[norm_index](query)
                norm_index += 1
            elif op == "ffn":
                query = self.ffns[ffn_index](query, None)
                ffn_index += 1
            else:
                raise ValueError(f"Unsupported op in SWNetLayer (out of scope): {op}")

        query = query.reshape(N, K, B, D)
        motion_q_out = query[:A]                       # [A, K, B, D]
        plan_q_out = query[A]                          # [K, B, D]
        return plan_q_out, motion_q_out


@MODELS.register_module()
class SWNet(TransformerLayerSequence):
    """SWNet decoder: every layer refines the plan trajectory and M trajectories per agent
    (motion_reg_branch[lvl] = M MLPs) and scores the modes (motion_cls_branches: the input of every layer
    + the final output -> L+1)."""

    def __init__(self, *args, return_intermediate: bool = False, **kwargs):
        super().__init__(*args, **kwargs)
        self.return_intermediate = return_intermediate

    def forward(
        self,
        config,
        plan_mode_query,         # [K, B, D]
        motion_rep_query_w,      # [A, K, B, D]
        plan_ref=None,           # [B, K, num_pose, 3]
        mode_ref_w=None,         # [B, K, A*M, num_pose, 3]
        plan_reg_branch=None,      # length L
        motion_reg_branch=None,    # length L of ModuleList(M)
        motion_cls_branches=None,  # length L+1, Linear(D, M) on the agent token
        patch_value=None,
        patch_coords=None,
        route_tokens=None,
        route_seg_valid=None,
    ):
        K, B, D = plan_mode_query.shape
        A = motion_rep_query_w.shape[0]
        AM = mode_ref_w.shape[2]
        M = AM // A
        num_pose = plan_ref.shape[-2]

        x0, x1 = config.grid_config["x"][0], config.grid_config["x"][1]
        y0, y1 = config.grid_config["y"][0], config.grid_config["y"][1]
        divisor = torch.tensor([x1 - x0, y1 - y0, 1.0], device=plan_mode_query.device)

        plan_q = plan_mode_query            # [K,B,D]
        motion_q_w = motion_rep_query_w     # [A,K,B,D]
        plan_ref_w = plan_ref               # [B,K,P,3]

        intermediate_ref: List[torch.Tensor] = []
        intermediate_plan_modes: List[torch.Tensor] = []
        motion_cls_list: List[torch.Tensor] = []

        for lid, layer in enumerate(self.layers):
            mode_cls = motion_cls_branches[lid](motion_q_w).permute(2, 1, 0, 3)      # [B,K,A,M]
            motion_cls_list.append(mode_cls)

            plan_q, motion_q_w = layer(
                plan_q, motion_q_w,
                plan_ref=plan_ref_w, mode_ref_w=mode_ref_w, motion_cls=mode_cls, M=M,
                patch_value=patch_value, patch_coords=patch_coords,
                route_tokens=route_tokens, route_seg_valid=route_seg_valid,
            )

            tmp_plan = plan_reg_branch[lid](plan_q).permute(1, 0, 2).reshape(B, K, num_pose - 1, 3)
            tmp_plan = tmp_plan / divisor
            motion_q_flat = motion_q_w.permute(1, 0, 2, 3).reshape(K * A, B, -1)
            tmp_mode = torch.stack(
                [head(motion_q_flat) for head in motion_reg_branch[lid]], dim=2)      # [K*A,B,M,T*3]
            tmp_mode = tmp_mode.permute(1, 0, 2, 3).reshape(B, K, AM, num_pose - 1, 3) / divisor

            new_plan_ref = plan_ref_w.clone()
            new_plan_ref[:, :, 1:] = tmp_plan + plan_ref_w[:, :, 1:]
            new_mode_ref = mode_ref_w.clone()
            new_mode_ref[:, :, :, 1:] = tmp_mode + mode_ref_w[:, :, :, 1:]
            plan_ref_w = new_plan_ref.detach()
            mode_ref_w = new_mode_ref.detach()

            if self.return_intermediate:
                intermediate_ref.append(torch.cat([new_mode_ref, new_plan_ref.unsqueeze(2)], dim=2))
                intermediate_plan_modes.append(plan_q)

        motion_cls_list.append(motion_cls_branches[-1](motion_q_w).permute(2, 1, 0, 3))  # [B,K,A,M]

        if self.return_intermediate:
            inter_ref = torch.stack(intermediate_ref)                                          # [L,B,K,A*M+1,P,3]
            inter_plan_mode = torch.stack(intermediate_plan_modes)                             # [L,K,B,D]
        else:
            inter_ref = torch.cat([mode_ref_w, plan_ref_w.unsqueeze(2)], dim=2)
            inter_plan_mode = plan_q

        # third output: the final agent queries (read by the Safety Guardrail)
        return inter_plan_mode, inter_ref, motion_q_w, motion_cls_list
