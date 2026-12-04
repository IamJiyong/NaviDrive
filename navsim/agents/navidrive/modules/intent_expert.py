"""IntentExpert: per-meta-action experts + a generalist, each with its own SWNet planning decoder (paper Sec. 3.4).

One module owns the whole planning stage: plan-anchor queries, sparse-world object filtering, the SWNet decoder of each
planning set (generalist = the generalist's set, experts[c] = the set of meta-action c; build_planning_set), output
decoding / scatter, the Safety Guardrail critic and, at inference, the guardrail's candidate selection.
Expert selection (select_expert): train = the GT meta-action label; eval = the IntentGuide argmax, or the generalist
when the meta-action confidence C < intent_expert_confidence_threshold (tau).
"""
import functools
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import torch
import torch.nn as nn

from mmengine.config import ConfigDict
from mmcv.cnn import Linear
from mmcv.cnn.bricks.transformer import build_positional_encoding

from navsim.agents.navidrive.modules.blocks import _get_clones, gen_sineembed_for_position, linear_relu_ln
from navsim.agents.navidrive.modules.intent_guide import META_ACTION_LEVEL, NUM_META_ACTIONS
from navsim.agents.navidrive.modules.route_encoder import RouteSegmentEncoder
from navsim.agents.navidrive.modules.safety_guardrail import SafetyGuardrail, select_trajectory
from navsim.agents.navidrive.modules.status_encoder import StatusAttentionEncoder
from navsim.agents.navidrive.modules.swnet import build_network  # also registers the SWNet decoder

# the 256 plan anchors (a subset of the GTRS 16384-trajectory vocabulary), resolved from the package location
PLAN_ANCHOR_PATH = Path(__file__).resolve().parents[4] / "trajectory_anchors" / "trajectory_anchors_256.npy"


def meta_action_confidence(probs, norm):
    """probs [B,K] softmax -> confidence C [B] in [0,1] (paper Eq. 1): max(0, 1 - sum_a p_a |l_a - l_a*| / Z),
    l = the directional level of each class, a* = the argmax, Z = norm (1.2 for the 5 meta-actions: a uniform
    distribution gives C = 0)."""
    level = probs.new_tensor(META_ACTION_LEVEL)
    dist = (level[None] - level[probs.argmax(-1)][:, None]).abs()                       # [B,K]
    return (1.0 - (probs * dist).sum(-1) / norm).clamp(min=0.0)


def select_expert(meta_action_logits, threshold, norm):
    """Inference expert choice: the IntentGuide argmax (c = 0..4 -> expert c), or -1 (the generalist) for the samples
    whose meta-action confidence C < threshold (tau). Returns (expert index [B], C [B], fallback [B] bool)."""
    index = meta_action_logits.argmax(-1)
    confidence = meta_action_confidence(meta_action_logits.float().softmax(-1), float(norm))
    fallback = confidence < float(threshold)
    return torch.where(fallback, torch.full_like(index, -1), index), confidence, fallback


def _pick_head(heads, cmd, bdim, x):
    """Per-sample head: sample b takes heads[cmd[b]](x); the batch is dim bdim of x."""
    out = torch.stack([h(x) for h in heads], 0)                                       # [H,...]
    idx = cmd.view([1] * (bdim + 1) + [-1] + [1] * (out.dim() - bdim - 2))
    return out.gather(0, idx.expand(1, *out.shape[1:])).squeeze(0)


def _route_rows(idx, fns, args, in_dims, out_dims):
    """Per-sample module set: the rows with idx == e run fns[e] only, then the outputs go back to the input row order.
    args[i] is split along in_dims[i] (None: passed whole); out_dims mirrors the output's tuple / list nesting
    (an int under a list applies to every element)."""
    rows, outs = [], []
    for e, fn in enumerate(fns):
        r = (idx == e).nonzero(as_tuple=True)[0]
        if r.numel() == 0:
            continue
        rows.append(r)
        outs.append(fn(*[a if d is None or a is None else a.index_select(d, r) for a, d in zip(args, in_dims)]))
    inv = torch.cat(rows).argsort()

    def merge(parts, d):
        if isinstance(parts[0], (tuple, list)):
            return type(parts[0])(merge([p[i] for p in parts], d[i] if isinstance(d, (tuple, list)) else d)
                                  for i in range(len(parts[0])))
        return torch.cat(parts, d).index_select(d, inv)

    return merge(outs, out_dims)


def select_topk(
    agent_boxes: torch.Tensor,
    plan_traj: torch.Tensor,
    valid_agent_mask: torch.Tensor,
    num_filtering_agent: int,
    grid_cfg: Dict[str, Any],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per anchor trajectory, the num_filtering_agent valid agents closest to it (min distance over time).
    Returns indices into agent_boxes [B,k,P] and their validity [B,k,P] (padding when fewer agents)."""
    B, max_agents, _ = agent_boxes.shape
    N_anchor = plan_traj.shape[1]

    k = num_filtering_agent
    # torch.topk requires k <= A', so use k_eff
    k_eff = min(k, max_agents)

    if max_agents == 0:
        topk_idx = agent_boxes.new_zeros((B, 0, N_anchor), dtype=torch.long)
        topk_valid = agent_boxes.new_zeros((B, 0, N_anchor), dtype=torch.bool)
        return topk_idx, topk_valid
    
    # agent_boxes: [B, A', C] (sigmoid-normalized xy), plan_anchor: [B, P, T, 3]
    agents_xy = agent_boxes[..., None, None, :2]      # [B, A', 1, 1, 2]
    pa_xy = plan_traj[:, None, ..., :2]           # [B, 1, P, T, 2]
    x0, x1, _ = grid_cfg['x']; y0, y1, _ = grid_cfg['y']
    agents_xy = agents_xy.clone()
    agents_xy[..., 0:1] = agents_xy[..., 0:1] * (x1 - x0) + x0
    agents_xy[..., 1:2] = agents_xy[..., 1:2] * (y1 - y0) + y0
        
    diff = agents_xy - pa_xy                        # [B, A', P, T, 2]
    l2 = torch.norm(diff, dim=-1).min(-1)[0]        # [B, A', P]  (min over T)

    # only valid (score-filtered) agents are candidates; padding rows get +inf
    valid_A = valid_agent_mask.unsqueeze(-1).expand(-1, -1, N_anchor)  # [B, A', P]
    l2 = l2.masked_fill(~valid_A, float('inf'))

    topk_idx = l2.topk(k=k_eff, dim=1, largest=False).indices        # [B, k_eff, P]
    # Whether each selection is valid (a real agent)
    topk_valid = torch.gather(valid_A, 1, topk_idx)                  # [B, k_eff, P]

    # Zero-pad if required K is larger than A' (max_true)
    if k_eff < k:
        pad_k = k - k_eff
        pad_idx = topk_idx.new_zeros(B, pad_k, N_anchor)             # [B, pad_k, P]
        pad_valid = topk_valid.new_zeros(B, pad_k, N_anchor)         # [B, pad_k, P]
        topk_idx = torch.cat([topk_idx, pad_idx], dim=1)             # [B, K, P]
        topk_valid = torch.cat([topk_valid, pad_valid], dim=1)       # [B, K, P]
    return topk_idx, topk_valid


def pack_selected(
    instance_query: torch.Tensor,
    output_coord_sigmoid: torch.Tensor,
    mask: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    # instance_query:        [B, N_agent, F]
    # output_coord_sigmoid:  [B, N_agent, C]
    # mask (bool):           [B, N_agent]  collect only True entries
    B, N_agent, F = instance_query.shape
    _, _, C = output_coord_sigmoid.shape

    num_true = mask.sum(dim=1)                 # [B]
    max_true = int(num_true.max().item())

    if max_true == 0:
        padded_queries = instance_query.new_zeros((B, 0, F))
        padded_coords  = instance_query.new_zeros((B, 0, C))
        sorted_idx = instance_query.new_full((B, 0), fill_value=N_agent, dtype=torch.long)
        valid_mask = sorted_idx != N_agent
        return padded_queries, padded_coords, sorted_idx, valid_mask

    # True keeps original index, False gets dummy=N_agent
    idx = torch.arange(N_agent, device=mask.device)[None, :].expand(B, -1)   # [B, N_agent]
    masked_idx = torch.where(mask, idx, torch.full_like(idx, N_agent))       # [B, N_agent]

    # Sort ascending so True indices come first, then slice to max_true
    sorted_idx = masked_idx.sort(dim=1, descending=False).values[:, :max_true]   # [B, max_true]
    valid_mask = (sorted_idx != N_agent)                                         # [B, max_true] (bool)

    # Safe index: replace dummy with 0 to prevent out-of-bounds
    safe_idx_q = torch.where(valid_mask, sorted_idx, torch.zeros_like(sorted_idx))  # [B, max_true]
    safe_idx_q = safe_idx_q.unsqueeze(-1).expand(-1, -1, F)                         # [B, max_true, F]
    safe_idx_c = safe_idx_q[:, :, :C]                                               # [B, max_true, C]

    gathered_q = instance_query.gather(1, safe_idx_q)          # [B, max_true, F]
    gathered_c = output_coord_sigmoid.gather(1, safe_idx_c)    # [B, max_true, C]

    # Zero out positions that were dummy
    padded_queries = gathered_q.masked_fill(~valid_mask.unsqueeze(-1), 0)
    padded_coords  = gathered_c.masked_fill(~valid_mask.unsqueeze(-1), 0)
        
    return padded_queries, padded_coords, sorted_idx, valid_mask



def build_planning_set(config):
    """One planning set (the generalist, or the expert of one meta-action): plan-anchor encoder, ego-status encoder,
    SWNet decoder, its per-layer plan heads (imitation cls, trajectory reg) and object-motion heads."""
    dim, L, M = config.tf_d_model, config.swnet_num_layers, config.num_motion_mode
    s = nn.ModuleDict()
    s["plan_anchor_encoder"] = nn.Sequential(*linear_relu_ln(dim, 1, 1, config.plan_input_dim), nn.Linear(dim, dim))
    # ego status: velocity (2) + acceleration (2)
    s["status_encoder"] = StatusAttentionEncoder(4, dim)
    s["plan_cls_branch"] = _get_clones(nn.Sequential(*linear_relu_ln(dim, 1, 2), nn.Linear(dim, 1)), L)
    s["plan_reg_branch"] = _get_clones(
        nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, dim), nn.ReLU(),
                      nn.Linear(dim, config.num_pose * 3)), L)
    _mreg = []
    for _ in range(config.num_reg_fcs):
        _mreg += [Linear(dim, dim), nn.ReLU()]
    _mreg.append(Linear(dim, config.num_pose * 3))
    # per decoder layer: M separate motion reg MLPs (one trajectory each); motion cls per layer input + final (L+1)
    s["motion_reg_branch"] = _get_clones(_get_clones(nn.Sequential(*_mreg), M), L)
    s["motion_cls_branch"] = _get_clones(nn.Linear(dim, M), L + 1)
    s["decoder"] = build_network(ConfigDict(config.swnet_decoder))
    return s


class IntentExpert(nn.Module):
    """Planning stage: anchor queries, sparse-world filtering, the planning sets (SWNet) and the Safety Guardrail."""

    def __init__(self, config):
        super().__init__()
        self._config = config
        dim = config.tf_d_model

        # plan queries: the 256 anchor worlds
        plan_anchor = np.load(PLAN_ANCHOR_PATH)
        if config.num_plan_anchor != len(plan_anchor):
            raise AssertionError(f"num_plan_anchor must be {len(plan_anchor)}, got {config.num_plan_anchor}")
        self.plan_anchor = nn.Parameter(torch.tensor(plan_anchor, dtype=torch.float32), requires_grad=False)
        # the planning sets: the generalist's and one per meta-action (experts[c] = meta-action c = 0..4)
        self.generalist = build_planning_set(config)
        self.experts = nn.ModuleList(build_planning_set(config) for _ in range(NUM_META_ACTIONS))
        # the route is decoder K/V: segment tokens read by the plan token's 'route_cross_attn' op
        self.route_encoder = RouteSegmentEncoder(dim, config.route_num_points)
        # object query = object_query_encoder(detection query) + object_kinematic_encoder(detected vel., acc.)
        self.object_query_encoder = nn.Sequential(
            nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, dim))
        self.num_kinematic = 4   # velocity(2) + acceleration(2) columns of the det boxes
        self.object_kinematic_encoder = nn.Sequential(
            nn.Linear(self.num_kinematic, dim), nn.ReLU(), nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, dim))
        # the filtered object query of each world -> the SWNet object token
        self.world_object_query_encoder = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, dim))

        # BEV patch K/V refiner, run once per forward and shared by every planning set and the Safety Guardrail:
        # self-attention over [register tokens, patches + grid PE]; the register tokens are dropped afterwards.
        token_dim = int(config.scene_token_dim)
        assert token_dim == dim, (
            f"global_cross_attn requires scene_token_dim ({token_dim}) == tf_d_model ({dim})")
        self._num_reg = int(config.swnet_patch_kv_register_tokens)
        self.patch_kv_register = nn.Parameter(torch.empty(self._num_reg, 1, dim))
        nn.init.trunc_normal_(self.patch_kv_register, std=0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=8, dim_feedforward=4 * dim, dropout=0.1,
            activation="gelu", batch_first=False, norm_first=True)
        self.patch_kv_self_attn = nn.TransformerEncoder(
            enc_layer, num_layers=int(config.swnet_patch_kv_self_attn_layers), norm=nn.LayerNorm(dim),
            enable_nested_tensor=False)
        self.patch_grid_pe = build_positional_encoding(ConfigDict(config.positional_encoding))

        # Safety Guardrail thresholds (inference selection, safety_guardrail.select_trajectory)
        self.guardrail_nc_threshold = float(config.guardrail_nc_threshold)
        self.guardrail_dac_threshold = float(config.guardrail_dac_threshold)
        self.guardrail_pwnc_threshold = float(config.guardrail_pwnc_threshold)
        self.guardrail_twdac_threshold = float(config.guardrail_twdac_threshold)
        self.export_candidates = bool(config.export_candidates)

        # Safety Guardrail critic on the K refined plan trajectories (sub-score, PwNC and TwDAC heads)
        assert int(config.guardrail_decoder["transformerlayers"]["embed_dims"]) == dim, (
            "guardrail_decoder embed_dims must match the plan decoder dim (shared patch K/V)")
        self.guardrail = SafetyGuardrail(config)

    def _planning_set(self, i):
        """Planning set i: 0 = the generalist, i >= 1 = experts[i - 1]."""
        return self.generalist if i == 0 else self.experts[i - 1]

    def _forward_expert_and_generalist(self, outputs_coord, output_coord_sigmoid, status_feature, output, training, patch_tokens,
                           route_centerline, route_centerline_mask, expert_index):
        """Training: the whole IntentExpert forward on a 2B batch, rows [:B] = the GT expert, rows [B:] = the
        generalist (index -1). Each output with 2B rows is split into <key> (expert) and <key>_generalist; other
        outputs are copied as they are. Samples never mix inside IntentExpert, so the expert rows equal a B forward."""
        B = status_feature.shape[0]
        det_last = self._config.detection_decoder['num_layers'] - 1

        def dup(x, dim=0):
            return None if x is None else torch.cat([x, x], dim)

        reads = [f"agent_labels_{det_last}", f"det_motion_query_{det_last}",
                 f"det_agent_motion_traj_{det_last}", f"det_agent_motion_cls_{det_last}"]
        out2 = {k: dup(output[k]) for k in reads if k in output}
        self.forward(dup(outputs_coord), dup(output_coord_sigmoid), dup(status_feature), out2, training,
                     patch_tokens=dup(patch_tokens), route_centerline=dup(route_centerline),
                     route_centerline_mask=dup(route_centerline_mask), _with_generalist=True,
                     expert_index=torch.cat([expert_index, torch.full_like(expert_index, -1)]))
        for k, v in out2.items():
            if k in reads:
                continue
            if torch.is_tensor(v) and v.dim() > 0 and v.shape[0] == 2 * B:
                output[k], output[k + "_generalist"] = v[:B], v[B:]
            else:
                output[k] = v

    def forward(self, outputs_coord, output_coord_sigmoid, status_feature, output, training, patch_tokens,
                route_centerline=None, route_centerline_mask=None, expert_index=None, _with_generalist=False):
        # expert_index [B]: -1 the generalist, c = 0..4 expert c (train: GT label, eval: IntentGuide).
        # Training runs the expert and the generalist as one 2B batch (_forward_expert_and_generalist).
        if training and not _with_generalist:
            return self._forward_expert_and_generalist(
                outputs_coord, output_coord_sigmoid, status_feature, output, training, patch_tokens,
                route_centerline, route_centerline_mask, expert_index)
        cfg = self._config
        N_agent = cfg.num_bounding_boxes
        grid_x, grid_y = cfg.grid_config['x'], cfg.grid_config['y']
        x0, x1, y0, y1 = grid_x[0], grid_x[1], grid_y[0], grid_y[1]
        L = cfg.swnet_num_layers
        device = status_feature.device
        B = status_feature.shape[0]
        # planning set per sample: 0 the generalist, c + 1 expert c
        set_index = expert_index + 1
        sets = [self._planning_set(i) for i in range(len(self.experts) + 1)]

        # --- Trajectory Anchor Encoding ---
        plan_anchor = self.plan_anchor.unsqueeze(0).repeat(B, 1, 1, 1)
        traj_pos_embed = gen_sineembed_for_position(plan_anchor, hidden_dim=16).flatten(-2)
        plan_anchor = plan_anchor[:, :, 4::5]
        ego_fut_mode = plan_anchor.shape[1]
        traj_feature = _route_rows(set_index, [s["plan_anchor_encoder"] for s in sets], [traj_pos_embed], [0], 0)
        sf = status_feature[:, -1] if status_feature.dim() > 2 else status_feature   # current [velocity(2), accel(2)]
        status_emb = _route_rows(set_index, [s["status_encoder"] for s in sets], [sf], [0], 0)
        output["expert_index"] = expert_index
        clss = [s["plan_cls_branch"] for s in sets]
        plan_cls_branch = [functools.partial(_pick_head, [c[lvl] for c in clss], set_index, 0)
                           for lvl in range(L)]                                    # plan_query [B,K,D]
        traj_feature = (traj_feature + status_emb[:, None]).view(B, ego_fut_mode, -1)
        output['plan_anchor'] = plan_anchor
        plan_traj = plan_anchor

        # --- Motion Query Encoding ---
        _, N_anchor, _ = traj_feature.shape
        det_last_layer = cfg.detection_decoder['num_layers'] - 1
        # the detection query refined by the object motion head
        src_query = output[f'det_motion_query_{det_last_layer}'][:, :N_agent]
        instance_query = self.object_query_encoder(src_query.clone())
        instance_query += self.object_kinematic_encoder(outputs_coord[:, :N_agent, -self.num_kinematic:].detach())

        # --- Sparse World Filtering ---
        scores_all = output[f'agent_labels_{det_last_layer}'][:, :N_agent].sigmoid()
        scores, _ = scores_all.max(dim=-1)
        output_coord_sigmoid = output_coord_sigmoid[:, :N_agent]
        _, N_q, F = instance_query.shape

        sel_query, sel_coord, det_sorted_idx, det_valid_mask = pack_selected(
            instance_query, output_coord_sigmoid, scores > cfg.det_filtering_threshold)
        topk_idx, topk_valid = select_topk(
            agent_boxes=sel_coord, plan_traj=plan_traj, valid_agent_mask=det_valid_mask,
            num_filtering_agent=cfg.num_filtering_agent, grid_cfg=cfg.grid_config,
        )
        Cc = output_coord_sigmoid.size(-1)
        if topk_idx.numel() > 0:
            idx_exp_F = topk_idx.unsqueeze(-1).expand(-1, -1, -1, F)
            idx_exp_C = topk_idx.unsqueeze(-1).expand(-1, -1, -1, Cc)
            sel_query_exp = sel_query.unsqueeze(2).expand(-1, -1, N_anchor, -1)
            sel_coord_exp = sel_coord.unsqueeze(2).expand(-1, -1, N_anchor, -1)
            instance_query = torch.gather(sel_query_exp, 1, idx_exp_F).masked_fill(~topk_valid.unsqueeze(-1), 0)
            output_coord_sigmoid = torch.gather(sel_coord_exp, 1, idx_exp_C).masked_fill(~topk_valid.unsqueeze(-1), 0)
        else:
            K_AF = cfg.num_filtering_agent
            topk_idx = instance_query.new_zeros((B, K_AF, plan_traj.size(1)), dtype=torch.long)
            topk_valid = instance_query.new_zeros((B, K_AF, plan_traj.size(1)), dtype=torch.bool)
            instance_query = instance_query.new_zeros((B, K_AF, N_anchor, F))
            output_coord_sigmoid = output_coord_sigmoid.new_zeros((B, K_AF, N_anchor, Cc))

        if det_sorted_idx.numel() > 0 and topk_idx.numel() > 0:
            det_sorted_idx_exp = det_sorted_idx.unsqueeze(2).expand(-1, -1, N_anchor)
            ins_orig_idx = torch.gather(det_sorted_idx_exp, 1, topk_idx).masked_fill(~topk_valid, 0)
        else:
            ins_orig_idx = instance_query.new_zeros((B, cfg.num_filtering_agent, N_anchor), dtype=torch.long)

        # ===== plan query/ref + agent poses =====
        A = instance_query.shape[1]            # num filtered agents
        K = N_anchor                           # plan-anchor "worlds"
        M = cfg.num_motion_mode
        AM = A * M

        # global cross-attn K/V: the scene tokens, refined once; inside the decoder the keys get RoPE at the
        # patch-center coords
        pt = patch_tokens.float()                                                       # [B,Cp,Hp,Wp]
        _, _, Hp, Wp = pt.shape
        patch_value = pt.flatten(2).permute(2, 0, 1).contiguous()                      # [HWp,B,D]
        # patch-center normalized coords (x=row/forward, y=col/lateral); token order n=ih*Wp+iw
        # matches the flatten(2) layout above. The RoPE global cross-attn rotates its keys by them.
        ih = torch.arange(Hp, device=device, dtype=pt.dtype).view(Hp, 1).expand(Hp, Wp)
        iw = torch.arange(Wp, device=device, dtype=pt.dtype).view(1, Wp).expand(Hp, Wp)
        patch_coords = torch.stack([(ih + 0.5) / Hp, (iw + 0.5) / Wp], dim=-1).reshape(Hp * Wp, 2)
        # patch-grid PE: the refiner's input PE
        patch_mask = torch.zeros((B, Hp, Wp), device=device, dtype=pt.dtype)
        grid_pe = self.patch_grid_pe(patch_mask).to(pt.dtype)                          # [B,D,Hp,Wp]
        grid_pe = grid_pe.flatten(2).permute(2, 0, 1).contiguous()                     # [HWp,B,D]
        sa_in = patch_value + grid_pe                                                  # [HWp,B,D]
        reg = self.patch_kv_register.expand(-1, B, -1).to(sa_in.dtype)                 # [Nreg,B,D]
        sa_x = torch.cat([reg, sa_in], dim=0)                                          # [Nreg+HWp,B,D]
        patch_value = self.patch_kv_self_attn(sa_x)[self._num_reg:]                    # patches only (registers dropped)

        plan_mode_query = traj_feature.permute(1, 0, 2).contiguous()                       # [K,B,D]
        zeros_p = plan_traj.new_zeros(B, K, 1, 3)
        plan_ref = torch.cat([zeros_p, plan_traj.clone()], dim=2)                          # [B,K,T+1,3]
        plan_ref[..., 0] = (plan_ref[..., 0] - x0) / (x1 - x0)
        plan_ref[..., 1] = (plan_ref[..., 1] - y0) / (y1 - y0)

        ocs = output_coord_sigmoid                                                          # [B,A,K,Cc]
        agent_yaw = torch.atan2(ocs[..., 2], ocs[..., 3])                                   # [B,A,K]
        agent_pos_n = torch.stack([ocs[..., 0], ocs[..., 1], agent_yaw], dim=-1)            # [B,A,K,3]

        # ----- SWNet: one query per agent per world, M initial trajectories from the object motion head -----
        motion_rep_query_w = self.world_object_query_encoder(instance_query).permute(1, 2, 0, 3).contiguous()  # [A,K,B,D]
        # the object motion head's M trajectories (agent-relative displacement, metres) per (agent, world)
        det_mm = output[f'det_agent_motion_traj_{det_last_layer}']               # [B,N,M,(1),T,3]
        if det_mm.dim() == 6:
            det_mm = det_mm.squeeze(3)                                           # [B,N,M,T,3]
        det_mm = det_mm.detach()
        gidx = ins_orig_idx.reshape(B, A * K, 1, 1, 1).expand(B, A * K, M, cfg.num_pose, 3)
        init_motion = torch.gather(det_mm, 1, gidx).reshape(
            B, A, K, M, cfg.num_pose, 3).permute(0, 2, 1, 3, 4, 5)               # [B,K,A,M,T,3] meters
        zeros_t0 = init_motion.new_zeros(B, K, A, M, 1, 3)
        mode_ref = torch.cat([zeros_t0, init_motion], dim=4)                        # [B,K,A,M,T+1,3]
        mode_ref[..., 0] = mode_ref[..., 0] / (x1 - x0)
        mode_ref[..., 1] = mode_ref[..., 1] / (y1 - y0)
        mode_ref = mode_ref + agent_pos_n.permute(0, 2, 1, 3)[:, :, :, None, None, :]  # + agent pos
        mode_ref_w = mode_ref.reshape(B, K, AM, cfg.num_pose + 1, 3)
        route_tokens, route_seg_valid = self.route_encoder(route_centerline, route_centerline_mask)
        route_tokens = route_tokens.permute(1, 0, 2).contiguous()                       # [S,B,D]

        def _set_decoder(s):
            return lambda pq, mq, pr, mr, pv, rt, rv: s["decoder"](
                cfg, pq, mq, plan_ref=pr, mode_ref_w=mr,
                plan_reg_branch=s["plan_reg_branch"], motion_reg_branch=s["motion_reg_branch"],
                motion_cls_branches=s["motion_cls_branch"], patch_value=pv, patch_coords=patch_coords,
                route_tokens=rt, route_seg_valid=rv)
        inter_plan_mode, inter_ref, final_rep_mode, motion_cls_list = _route_rows(
            set_index, [_set_decoder(s) for s in sets],
            [plan_mode_query, motion_rep_query_w, plan_ref, mode_ref_w, patch_value, route_tokens, route_seg_valid],
            [1, 2, 0, 0, 1, 1, 0], (2, 1, 2, 0))   # inter_ref [L,B,K,A*M+1,T+1,3]; motion_cls_list len L+1 [B,K,A,M]
        motion_init = init_motion.permute(0, 2, 3, 1, 4, 5)                              # [B,A,M,K,T,3] agent-rel m

        # --- refs -> [L,B,A*M+1,K,T+1,3]; split plan / modes ---
        plan_query = inter_plan_mode.permute(0, 2, 1, 3)                       # [L,B,K,D]
        intermediate_reference_points = inter_ref.permute(0, 1, 3, 2, 4, 5)    # [L,B,A*M+1,K,T+1,3]
        plan_irp = intermediate_reference_points[:, :, AM, :, 1:]              # [L,B,K,T,3]
        mode_irp = intermediate_reference_points[:, :, :AM, :, 1:]             # [L,B,A*M,K,T,3]

        # --- Planning decoding (in place: plan_irp is a view of inter_ref, whose plan slice ends up in metres) ---
        plan_reg_pred = plan_traj
        plan_cls = None
        for lvl in range(plan_query.shape[0]):
            plan_reg_pred = plan_irp[lvl]
            plan_reg_pred[..., 0:1] = plan_reg_pred[..., 0:1] * (grid_x[1] - grid_x[0]) + grid_x[0]
            plan_reg_pred[..., 1:2] = plan_reg_pred[..., 1:2] * (grid_y[1] - grid_y[0]) + grid_y[0]
            plan_cls = plan_cls_branch[lvl](plan_query[lvl]).squeeze(-1)
            output[f"plan_traj_{lvl}"] = plan_reg_pred
            output[f"plan_traj_cls_{lvl}"] = plan_cls

        # --- Safety Guardrail critic (train + eval) on the final plan trajectories ---
        # context: final agent queries + normalized final mode refs + final mode scores (the in-place metre decode
        # above only touched the plan slice of inter_ref); the critic query starts from the final plan query
        safety_logits, (safety_pq, safety_aq) = self.guardrail(
            plan_reg_pred.detach(), status_feature, patch_value, patch_coords,
            final_rep_mode, inter_ref[-1][:, :, :AM], motion_cls_list[-1], inter_plan_mode[-1])
        for name, logit in safety_logits.items():
            output[f"guardrail_{name}_logits"] = logit

        # --- Pair-wise NC head: concat(safety agent query, safety plan query) -> per-timestep logits ---
        pq = safety_pq.permute(1, 0, 2)                                                 # [B,K,D]
        aq = safety_aq.permute(2, 0, 1, 3)                                              # [B,A,K,D]
        pair_in = torch.cat([aq, pq[:, None].expand(-1, A, -1, -1)], dim=-1)            # [B,A,K,2D]
        pair_pred = self.guardrail.pwnc_head(pair_in)                                   # [B,A,K,T]
        pnc_full = pair_pred.new_zeros(B, N_agent, K, cfg.num_pose)
        if ins_orig_idx.numel() > 0:
            src = pair_pred.masked_fill(~topk_valid[..., None], 0)
            idx = ins_orig_idx[..., None].expand(B, A, K, cfg.num_pose)
            pnc_full = pnc_full.scatter_(1, idx, src)
        output['guardrail_pwnc_logits'] = pnc_full                                      # [B,N,K,T]

        # --- Time-wise DAC head: safety plan query -> per-world per-timestep off-road logits ---
        pq = safety_pq.permute(1, 0, 2)                                                 # [B,K,D]
        output['guardrail_twdac_logits'] = self.guardrail.twdac_head(pq)                # [B,K,T]

        # --- Motion prediction decoding (per agent and mode) ---
        agent_xy_BAK = output_coord_sigmoid[..., :2]                                        # [B,A,K,2]
        motion_layer = L + 1
        for lvl in range(motion_layer):
            if lvl == 0:
                motion6 = motion_init                                                       # [B,A,M,K,T,3] agent-rel m
            else:
                motion6 = mode_irp[lvl - 1].reshape(B, A, M, K, cfg.num_pose, 3).clone()    # [B,A,M,K,T,3] normalized
                motion6[..., :2] -= agent_xy_BAK[:, :, None, :, None, :]
                motion6[..., 0:1] *= (grid_x[1] - grid_x[0])
                motion6[..., 1:2] *= (grid_y[1] - grid_y[0])

            full = torch.zeros(B, N_agent, M, K, cfg.num_pose, 3, device=motion6.device, dtype=motion6.dtype)
            mask_full = torch.zeros(B, N_agent, K, dtype=torch.bool, device=device)
            if ins_orig_idx.numel() > 0:
                src = motion6.masked_fill(~topk_valid[:, :, None, :, None, None], 0)
                idx = ins_orig_idx[:, :, None, :, None, None].expand(B, A, M, K, cfg.num_pose, 3)
                motion6 = full.scatter_(1, idx, src)                                        # [B,N,M,K,T,3]
                mask_full = mask_full.scatter_(1, ins_orig_idx, topk_valid)
            else:
                motion6 = full
            output['agent_valid_mask'] = mask_full
            output[f"agent_motion_traj_{lvl}"] = motion6                                    # [B,N,M,K,T,3]

            mc = motion_cls_list[min(lvl, len(motion_cls_list) - 1)].permute(0, 2, 3, 1)  # [B,A,M,K]
            mc_full = torch.zeros(B, N_agent, M, K, device=motion6.device, dtype=mc.dtype)
            if ins_orig_idx.numel() > 0:
                mc_full = mc_full.scatter_(
                    1, ins_orig_idx[:, :, None, :].expand(B, A, M, K),
                    mc.masked_fill(~topk_valid[:, :, None, :], 0))
            output[f"agent_motion_cls_{lvl}"] = mc_full                                 # [B,N,M,K]

            if not training:
                mode_idx = plan_cls.argmax(dim=-1)                                      # [B] best world
                gw = mode_idx[:, None, None, None, None, None].expand(B, N_agent, M, 1, cfg.num_pose, 3)
                output[f"agent_motion_traj_{lvl}"] = torch.gather(motion6, 3, gw).squeeze(3)  # [B,N,M,T,3]
                gwc = mode_idx[:, None, None, None].expand(B, N_agent, M, 1)
                output[f"agent_motion_cls_{lvl}"] = torch.gather(mc_full, 3, gwc).squeeze(3)  # [B,N,M]

        # --- Safety Guardrail selection (inference only) ---
        if not training:
            select_trajectory(output, plan_cls, plan_reg_pred, self.guardrail_nc_threshold, self.guardrail_dac_threshold,
                              self.guardrail_pwnc_threshold, self.guardrail_twdac_threshold,
                              cfg.trajectory_sampling.num_poses, export=self.export_candidates)
