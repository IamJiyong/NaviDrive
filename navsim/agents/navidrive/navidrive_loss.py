from typing import Dict, List
from scipy.optimize import linear_sum_assignment
import numpy as np
import torch
import torch.nn.functional as F

from navsim.agents.navidrive.navidrive_config import NaviDriveConfig

from mmdet.models.utils import multi_apply
from mmdet.models.task_modules import AssignResult


def py_sigmoid_focal_loss(pred,
                          target,
                          gamma=2.0,
                          alpha=0.25):
    """Sigmoid focal loss (Lin et al., 2017) of logits pred (N, C) vs target, mean over all elements."""
    pred_sigmoid = pred.sigmoid()
    target = target.type_as(pred)
    # Actually, pt here denotes (1 - pt) in the Focal Loss paper
    pt = (1 - pred_sigmoid) * target + pred_sigmoid * (1 - target)
    # Thus it's pt.pow(gamma) rather than (1 - pt).pow(gamma)
    focal_weight = (alpha * target + (1 - alpha) *
                    (1 - target)) * pt.pow(gamma)
    loss = F.binary_cross_entropy_with_logits(
        pred, target, reduction='none') * focal_weight
    return loss.mean()


def softmax_focal(ce, gamma, alpha=1.0):
    """Softmax focal loss alpha * (1 - p_t)^gamma * CE from the per-sample cross-entropy ce (p_t = exp(-ce))."""
    return alpha * (1 - torch.exp(-ce)) ** gamma * ce


def binary_focal_with_logits(logits, targets, alpha=0.25, gamma=2.0, eps=1e-6):
    """Per-element sigmoid focal loss (no reduction); targets in {0, 1}."""
    ce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    p = torch.sigmoid(logits)
    p_t = p * targets + (1 - p) * (1 - targets)        # p_t = p if y=1 else 1-p
    alpha_t = alpha * targets + (1 - alpha) * (1 - targets)

    focal = alpha_t * (1 - p_t).clamp(min=eps).pow(gamma) * ce
    return focal


class SamplingResult:
    """Bbox sampling result."""

    def __init__(self, pos_inds, neg_inds, bboxes, gt_bboxes, assign_result,
                 gt_flags):
        self.pos_inds = pos_inds
        self.neg_inds = neg_inds
        self.pos_bboxes = bboxes[pos_inds]
        self.neg_bboxes = bboxes[neg_inds]
        self.pos_is_gt = gt_flags[pos_inds]

        self.num_gts = gt_bboxes.shape[0]
        self.pos_assigned_gt_inds = assign_result.gt_inds[pos_inds] - 1

        if gt_bboxes.numel() == 0:
            # no GT: empty targets
            assert self.pos_assigned_gt_inds.numel() == 0
            self.pos_gt_bboxes = torch.empty_like(gt_bboxes).view(-1, 4)
        else:
            if len(gt_bboxes.shape) < 2:
                gt_bboxes = gt_bboxes.view(-1, 4)

            self.pos_gt_bboxes = gt_bboxes[self.pos_assigned_gt_inds.long(), :]

        if assign_result.labels is not None:
            self.pos_gt_labels = assign_result.labels[pos_inds]
        else:
            self.pos_gt_labels = None

# ---------------------------------------------------------------------------
# Hungarian matching costs
# ---------------------------------------------------------------------------
@torch.no_grad()
def _focal_cost_multiclass(gt_labels: torch.Tensor,
                           cls_logits: torch.Tensor,
                           alpha=0.25, gamma=2.0,
                           eps: float = 1e-8) -> torch.Tensor:
    """Sigmoid focal cost: cls_logits [Nq, K], gt_labels [Ng] in 0..K-1 -> [Nq, Ng]."""
    p = cls_logits.sigmoid()  # [Nq, K]

    neg_cost = -(1 - p + eps).log() * (1 - alpha) * p.pow(gamma)          # [Nq, K]
    pos_cost = -(p + eps).log() * alpha * (1 - p).pow(gamma)              # [Nq, K]

    cost = pos_cost[:, gt_labels] - neg_cost[:, gt_labels]                # [Nq, Ng]
    return cost

@torch.no_grad()
def _l1_cost_single_updated_3d(
    gt_states: torch.Tensor, pred_states: torch.Tensor, gt_valid: torch.Tensor
) -> torch.Tensor:
    """L1 box cost -> [Num_query, Num_gt].

    gt_states: [Num_gt, 7(+)] (x, y, yaw, l, w, z, h, ...); pred_states: [Num_query, 8(+)] (x, y, sin, cos, logl, logw,
    z, logh, ...); gt_valid: [Num_gt] bool.
    """
    # pred vector: (x, y, logl, logw, sin, cos, z, logh)
    pred_ = pred_states.detach().clone()[:, [0, 1, 4, 5, 2, 3, 6, 7]]            

    # gt vector: (x, y, logl, logw, sin, cos, z, logh)
    gt_x = gt_states[..., 0:1].clone()
    gt_y = gt_states[..., 1:2].clone()
    gt_l = gt_states[..., 3:4].clone().log()
    gt_w = gt_states[..., 4:5].clone().log()
    gt_yaw = gt_states[..., 2:3].clone()
    gt_sin = gt_yaw.sin()
    gt_cos = gt_yaw.cos()
    gt_z = gt_states[..., 5:6].clone()
    gt_h = gt_states[..., 6:7].clone().log()


    # Exclude velocity when computing regression cost
    normalized_gt = torch.cat((gt_x, gt_y, gt_l, gt_w, gt_sin, gt_cos, gt_z, gt_h), dim=-1)

    normalized_gt = normalized_gt[:, None, :].detach()  # (num_gt, 1, 8)
    normalized_pred = pred_[None, :, :].detach()        # (1, num_q, 8)

    l1_cost = gt_valid[..., None].float() * (normalized_gt - normalized_pred).abs().sum(dim=-1)
    l1_cost = l1_cost.permute(1, 0)
    return l1_cost


# ---------------------------------------------------------------------------
# IntentExpert / Safety Guardrail losses
# ---------------------------------------------------------------------------
def plan_imitation_loss(targets, predictions, config, loss_dict, cls_target_list):
    """Planning loss of every decoder layer: imitation-score focal loss towards the anchor closest to the GT trajectory
    + L1 of that candidate. Fills loss_dict, appends the per-layer anchor targets to cls_target_list, returns the sum."""
    loss = 0
    num_plan_layers = config.swnet_num_layers
    for l_d in range(num_plan_layers):
        poses_reg = predictions[f'plan_traj_{l_d}']
        poses_cls = predictions[f'plan_traj_cls_{l_d}']
        plan_anchor = predictions['plan_anchor'] # [B,K,T,3]
                
        bs, num_mode, ts, d = poses_reg.shape 
        target_traj = targets["trajectory"]
        dist = torch.linalg.norm(target_traj.unsqueeze(1)[...,:2] - plan_anchor[..., :2], dim=-1)
        dist = dist.mean(dim=-1)
        mode_idx = torch.argmin(dist, dim=-1)

        cls_target = mode_idx
        cls_target_list.append(cls_target.long())
        mode_idx = mode_idx[...,None,None,None].repeat(1,1,ts,d)
        best_reg = torch.gather(poses_reg, 1, mode_idx).squeeze(1)
        target_classes_onehot = torch.zeros([bs, num_mode],
                                            dtype=poses_cls.dtype,
                                            layout=poses_cls.layout,
                                            device=poses_cls.device)
        target_classes_onehot.scatter_(1, cls_target.unsqueeze(1), 1)

        loss_cls = config.trajectory_weight * \
            config.trajectory_cls_weight * \
            py_sigmoid_focal_loss(
            poses_cls,
            target_classes_onehot,
            gamma=2.0,
            alpha=0.25,
        )
        reg_l1 = F.l1_loss(best_reg, target_traj, reduction='none')        # [B,T,D]
        reg_loss = config.trajectory_weight * config.trajectory_reg_weight * reg_l1.mean()
        loss_dict[f'trajectory_reg_{l_d}_loss'] = reg_loss
        loss_dict[f'trajectory_cls_{l_d}_loss'] = loss_cls
        loss += loss_cls + reg_loss
    return loss


def _generalist_view(d):
    """d with every <k>_generalist value under <k> (the generalist's outputs / GT)."""
    return {**d, **{k[:-len("_generalist")]: v for k, v in d.items() if k.endswith("_generalist")}}


def swnet_losses(config, predictions, targets, loss, loss_dict, cls_target_list,
                 gt_labels_list, gt_bboxes_list, gt_valid, motion_cache=None):
    """loss + the losses on the outputs of one planning set (planning, Safety Guardrail sub-scores, object motion,
    PwNC, TwDAC); fills loss_dict and cls_target_list. motion_cache: shared by the expert and generalist passes, so the
    motion matching runs once."""
    loss += plan_imitation_loss(targets, predictions, config, loss_dict, cls_target_list)

    # Safety Guardrail sub-scores: BCE per candidate on the PDM sub-scores of the final trajectories (GT: train only)
    if "safety_target_scores" in targets:
        ts = targets["safety_target_scores"]  # (B,K,9): NC, DAC, EP, TTC, comfort, DDC, TLC, LK, final
        s_dtype = predictions["guardrail_no_at_fault_collisions_logits"].dtype
        gt_nc, gt_dac, gt_ep, gt_ttc, gt_comfort, gt_ddc = [ts[..., i].to(s_dtype) for i in range(6)]

        def _three_to_two(x):  # PDM 3-level {0, 0.5, 1} -> binary (0.5 -> 0)
            x = x.clone()
            x[x == 0.5] = 0.0
            return x

        safety_da_loss = F.binary_cross_entropy_with_logits(
            predictions["guardrail_drivable_area_compliance_logits"], gt_dac)
        ttc_mask = (gt_ttc != 2.0).to(s_dtype)  # 2.0 = invalid/unscored
        safety_ttc_loss = F.binary_cross_entropy_with_logits(
            predictions["guardrail_time_to_collision_within_bound_logits"], gt_ttc,
            ttc_mask, reduction="sum") / ttc_mask.sum().clamp(min=1.0)
        safety_noc_loss = F.binary_cross_entropy_with_logits(
            predictions["guardrail_no_at_fault_collisions_logits"], _three_to_two(gt_nc))
        safety_progress_loss = F.binary_cross_entropy_with_logits(
            predictions["guardrail_ego_progress_logits"], gt_ep)
        safety_ddc_loss = F.binary_cross_entropy_with_logits(
            predictions["guardrail_driving_direction_compliance_logits"], _three_to_two(gt_ddc))
        safety_comfort_loss = F.binary_cross_entropy_with_logits(
            predictions["guardrail_comfort_logits"], gt_comfort)
        safety_score_loss = (safety_da_loss + safety_ttc_loss + safety_noc_loss
                             + safety_progress_loss + safety_ddc_loss + safety_comfort_loss) \
            * config.guardrail_score_loss_weight
        loss_dict.update({
            "guardrail_dac_loss": safety_da_loss, "guardrail_ttc_loss": safety_ttc_loss,
            "guardrail_nc_loss": safety_noc_loss, "guardrail_ep_loss": safety_progress_loss,
            "guardrail_ddc_loss": safety_ddc_loss, "guardrail_comfort_loss": safety_comfort_loss,
        })
        # TLC, LK: columns 6, 7 (binary)
        gt_tlc, gt_lk = ts[..., 6].to(s_dtype), ts[..., 7].to(s_dtype)
        safety_tlc_loss = F.binary_cross_entropy_with_logits(
            predictions["guardrail_traffic_light_compliance_logits"], gt_tlc)
        safety_lk_loss = F.binary_cross_entropy_with_logits(
            predictions["guardrail_lane_keeping_logits"], gt_lk)
        safety_score_loss = safety_score_loss \
            + (safety_tlc_loss + safety_lk_loss) * config.guardrail_score_loss_weight
        loss_dict.update({"guardrail_tlc_loss": safety_tlc_loss, "guardrail_lk_loss": safety_lk_loss})
        loss += safety_score_loss
        loss_dict["guardrail_score_loss"] = safety_score_loss

    cls_target_list[0] = cls_target_list[1]

    filtered_targets = _filter_multiclass_targets_as_lists(targets, class_names=config.det_class_names)
    
    gt_motion_traj = filtered_targets["motion_traj"]
    gt_motion_mask = filtered_targets["motion_mask"]

    reg_loss, cls_loss, assign_result = motion_loss(
        config, predictions, gt_labels_list, gt_bboxes_list, gt_motion_traj, gt_motion_mask, gt_valid, cls_target_list,
        cache=motion_cache)

    motion_layers = config.swnet_num_layers + 1
    for l_d in range(motion_layers):
        loss_dict[f'motion_reg_{l_d}_loss'] = reg_loss[l_d] * config.motion_loss_weight
        loss_dict[f'motion_cls_{l_d}_loss'] = cls_loss[l_d] * config.motion_loss_weight

        motion_reg_loss = reg_loss[l_d] * config.motion_loss_weight
        motion_cls_loss = cls_loss[l_d] * config.motion_loss_weight

        loss += motion_reg_loss + motion_cls_loss

    # PwNC: label 1 per (matched agent, candidate, pose), 0 at the at-fault collisions of the PDM simulation (train only)
    if 'pwnc_gt' in targets:
        assert 'agent_token_ids' in targets, (
            "pair-wise NC needs targets['agent_token_ids'] — regenerate the training cache")
        pred = predictions['guardrail_pwnc_logits']                                # (B,N,K,T)
        B_p, _, K_p, T_p = pred.shape
        pair_nc_losses = []
        for b in range(B_p):
            ar = assign_result[b]
            pos_ind = torch.nonzero(ar.gt_inds > 0, as_tuple=False).squeeze(-1).unique()
            if pos_ind.numel() == 0:
                continue
            pos_gt_inds = (ar.gt_inds[pos_ind] - 1).long()
            gt_ids = targets['agent_token_ids'][b][gt_valid[b]][pos_gt_inds]       # (P,)
            id2row = {int(i): r for r, i in enumerate(gt_ids.tolist())}
            gt = pred.new_ones(pos_ind.numel(), K_p, T_p)
            for k, tokmap in enumerate(targets['pwnc_gt'][b]):
                for tid, pose_idcs in tokmap.items():
                    r = id2row.get(int(tid))
                    if r is not None:
                        gt[r, k, pose_idcs] = 0.0
            p_b = torch.clamp(pred[b, pos_ind], -100, 100)                          # (P,K,T)
            l_b = F.binary_cross_entropy_with_logits(p_b, gt, reduction='none')
            m = predictions['agent_valid_mask'][b][pos_ind][..., None].expand_as(l_b).to(l_b.dtype)
            pair_nc_losses.append((l_b * m).sum() / m.sum().clamp_min(1.0))
        pair_nc_loss = (sum(pair_nc_losses) / len(pair_nc_losses)) if pair_nc_losses \
            else predictions['guardrail_pwnc_logits'].new_tensor(0.0)
        loss_dict['guardrail_pwnc_loss'] = pair_nc_loss * config.guardrail_pwnc_loss_weight
        loss += pair_nc_loss * config.guardrail_pwnc_loss_weight

    # TwDAC: label 1 per (candidate, pose), 0 where the PDM simulation leaves the drivable area (train only)
    if 'twdac_gt' in targets:
        pred = predictions['guardrail_twdac_logits']                            # (B,K,T)
        B_p, K_p, T_p = pred.shape
        gt = pred.new_ones(B_p, K_p, T_p)
        for b in range(B_p):
            for k, pose_idcs in enumerate(targets['twdac_gt'][b]):
                if pose_idcs:
                    gt[b, k, pose_idcs] = 0.0
        p = torch.clamp(pred, -100, 100)
        twdac_loss = F.binary_cross_entropy_with_logits(p, gt, reduction='mean')
        loss_dict['guardrail_twdac_loss'] = twdac_loss * config.guardrail_twdac_loss_weight
        loss += twdac_loss * config.guardrail_twdac_loss_weight
    return loss


def navidrive_loss(
    targets: Dict[str, torch.Tensor],
    predictions: Dict[str, torch.Tensor],
    config: NaviDriveConfig,
):
    """Training loss (paper Sec. "Loss Function"): weighted sum of detection, BEV segmentation (+ drivable area and
    occupancy), meta-action, planning, object-motion and Safety Guardrail terms. Returns the loss dict; 'loss' is
    the total."""

    gt_state_key = 'agent_states_3d'

    loss_dict = {}

    # ----- Object Detection -----
    loss = predictions['agent_labels_0'].new_zeros(1)[0]

    gt_valid = (targets["agent_labels"] != -1)
    gt_labels = targets["agent_labels"]

    gt_bboxes_list = [targets[gt_state_key][b_id][gt_valid[b_id]] for b_id in range(predictions['agent_labels_0'].shape[0])]
    gt_labels_list = [gt_labels[b_id][gt_valid[b_id]] for b_id in range(predictions['agent_labels_0'].shape[0])]

    all_gt_bboxes_list = [gt_bboxes_list for _ in range(config.detection_decoder['num_layers'])]
    all_gt_labels_list = [gt_labels_list for _ in range(config.detection_decoder['num_layers'])]
    config_list = [config for _ in range(config.detection_decoder['num_layers'])]
    
    all_bbox_preds = [predictions[f'agent_states_{l_d}'] for l_d in range(config.detection_decoder['num_layers'])]
    all_cls_scores = [predictions[f'agent_labels_{l_d}'] for l_d in range(config.detection_decoder['num_layers'])]


    # det_assign: per layer {group: per-sample assignment}, reused by the det-MLP motion loss
    losses_cls, losses_bbox, losses_vel, losses_acc, det_assign = multi_apply(
        _agent_loss_single_updated_multi_class_group_acc, all_bbox_preds, all_cls_scores,
        all_gt_bboxes_list, all_gt_labels_list, config_list
    )

    for d_l in range(config.detection_decoder['num_layers']):
        loss = loss + (losses_bbox[d_l] * config.agent_box_weight + losses_cls[d_l] * config.agent_class_weight) 
        loss_dict[f'agent_states_{d_l}_loss'] = losses_bbox[d_l] * config.agent_box_weight
        loss_dict[f'agent_label_{d_l}_loss'] = losses_cls[d_l] * config.agent_class_weight 
        loss_dict[f'agent_velocity_{d_l}_loss'] = losses_vel[d_l] * config.agent_vel_weight 
        loss = loss + losses_vel[d_l] * config.agent_vel_weight

        acc_loss = losses_acc[d_l]
        loss_dict[f'agent_acc_{d_l}_loss'] = acc_loss * config.agent_acc_weight
        loss = loss + acc_loss * config.agent_acc_weight

    # ----- BEV Segmentation -----
    bev_semantic_loss = loss.new_zeros(())
    class_weights = torch.tensor(
        [0.2121, 0.3693, 0.8473, 0.7267, 1.8056, 1.0974, 1.9416],
        device=predictions["bev_semantic_map"].device,
        dtype=torch.float32,
    )
    bev_logits = predictions["bev_semantic_map"]
    bev_logits = torch.nan_to_num(bev_logits, nan=0.0, posinf=50.0, neginf=-50.0)
    bev_target = targets["bev_semantic_map"]
    if bev_target.dtype.is_floating_point:
        bev_target = torch.nan_to_num(bev_target, nan=-1.0, posinf=-1.0, neginf=-1.0)
    bev_target = bev_target.long()

    num_classes = bev_logits.shape[1]
    valid_mask = (bev_target >= 0) & (bev_target < num_classes)
    if valid_mask.any():
        flat_logits = bev_logits.permute(0, 2, 3, 1)[valid_mask]
        flat_target = bev_target[valid_mask]
        with torch.autocast("cuda", enabled=False):
            bev_semantic_loss = F.cross_entropy(
                flat_logits.float(),
                flat_target,
                weight=class_weights,
                reduction='mean',
            )
        bev_semantic_loss = torch.nan_to_num(bev_semantic_loss, nan=0.0, posinf=0.0, neginf=0.0)
    else:
        # no valid BEV label in the batch
        bev_semantic_loss = bev_logits.sum() * 0.0
    loss_dict['bev_semantic_valid_ratio'] = valid_mask.float().mean()
    loss += config.bev_semantic_weight * bev_semantic_loss 
    loss_dict.update({
        'loss': loss,
        'bev_semantic_loss': config.bev_semantic_weight*bev_semantic_loss,
    })

    drivable_class_weights = torch.tensor([0.2121, 0.3693, 0.8473, 0.7267]).to(predictions["bev_semantic_map"].device)
    bev_drivable_area_loss = F.binary_cross_entropy_with_logits(
        predictions['bev_drivable_area_map'], 
        targets["bev_semantic_map_multi_class"][:,:4].float(), 
        weight=drivable_class_weights.unsqueeze(-1).unsqueeze(-1), 
        reduction='mean'
    )
    loss += bev_drivable_area_loss * config.bev_drivable_area_loss_weight
    loss_dict['bev_drivable_area_loss'] = bev_drivable_area_loss * config.bev_drivable_area_loss_weight


    # ----- 3D Occupancy Prediction -----
    occ_pred = predictions["occ_pred"]
    occ_device = occ_pred.device
    occ_dtype = loss.dtype
    occ_loss = torch.zeros((), device=occ_device, dtype=occ_dtype)
    occ_valid_ratio = torch.zeros((), device=occ_device, dtype=occ_dtype)

    occ_weight = float(config.occ_loss_weight)

    # samples without occupancy GT (occ_valid_mask False, e.g. CFN-Aug) are masked out of the cross-entropy
    if (
        occ_weight > 0.0
        and
        ("occ_gt" in targets)
        and ("occ_valid_mask" in targets)
    ):
        occ_logits = torch.nan_to_num(occ_pred, nan=0.0, posinf=30.0, neginf=-30.0)
        occ_target = targets["occ_gt"].long().to(occ_logits.device)
        # the GT covers the full pc_range, the head predicts occ_h rows: crop the GT (logits [..., num_classes])
        pred_spatial = occ_logits.shape[1:-1]
        gt_spatial = occ_target.shape[1:]
        if pred_spatial != gt_spatial:
            slices = (slice(None),) + tuple(slice(0, p) for p in pred_spatial)
            occ_target = occ_target[slices]

        # occ_valid_mask to the occ_target shape (caches may carry a trailing dim of 3 or 1)
        mask = targets['occ_valid_mask'].to(occ_logits.device).to(torch.bool)
        while mask.ndim > occ_target.ndim:
            mask = mask.all(dim=-1)
        while mask.ndim < occ_target.ndim:
            mask = mask.unsqueeze(-1)
        if mask.ndim == occ_target.ndim and mask.shape[-1] not in (1, occ_target.shape[-1]):
            mask = mask.all(dim=-1, keepdim=True)
        if mask.shape[-1] == 1 and occ_target.shape[-1] != 1:
            mask = mask.expand(*mask.shape[:-1], occ_target.shape[-1])

        valid_label_mask = (occ_target >= 0) & (occ_target < int(config.occ_num_classes))
        valid_mask = mask & valid_label_mask
        occ_valid_ratio = valid_mask.float().mean()
        # ignore_index CE: every rank runs the same-shape op whatever its valid voxel count; [B,...,C] -> [B,C,...]
        if occ_logits.ndim != occ_target.ndim + 1:
            raise ValueError(
                f"occ logits/target ndim mismatch: logits={tuple(occ_logits.shape)} target={tuple(occ_target.shape)}"
            )
        occ_logits_for_ce = occ_logits.movedim(-1, 1).float().contiguous()
        ignore_index = -100
        occ_target_for_ce = occ_target.clone()
        occ_target_for_ce[~valid_mask] = ignore_index
        valid_count = valid_mask.sum().to(occ_logits_for_ce.dtype).clamp_min(1.0)
        with torch.autocast("cuda", enabled=False):
            occ_loss_sum = F.cross_entropy(
                occ_logits_for_ce,
                occ_target_for_ce,
                reduction="sum",
                ignore_index=ignore_index,
            )
            occ_loss = occ_loss_sum / valid_count
        occ_loss = torch.nan_to_num(occ_loss, nan=0.0, posinf=0.0, neginf=0.0)

    occ_loss = torch.nan_to_num(occ_loss, nan=0.0, posinf=0.0, neginf=0.0)
    occ_valid_ratio = torch.nan_to_num(occ_valid_ratio, nan=0.0, posinf=0.0, neginf=0.0)

    loss += occ_weight * occ_loss
    loss_dict.update({
        'loss': loss,
        'occ_loss': occ_weight * occ_loss,
        'occ_valid_ratio': occ_valid_ratio,
    })

    cls_target_list = [predictions['bev_semantic_map'].new_zeros(predictions['bev_semantic_map'].shape[0]).long()]

    # IntentExpert losses; training: once for the GT expert and once for the generalist (*_generalist keys), averaged
    swnet_gt = (gt_labels_list, gt_bboxes_list, gt_valid)
    if "plan_traj_0_generalist" in predictions:
        motion_cache, generalist_dict = {}, {}
        generalist_cls = [cls_target_list[0]]
        loss_e = swnet_losses(config, predictions, targets, 0.0, loss_dict, cls_target_list,
                              *swnet_gt, motion_cache=motion_cache)
        loss_g = swnet_losses(config, _generalist_view(predictions), _generalist_view(targets), 0.0, generalist_dict,
                              generalist_cls, *swnet_gt, motion_cache=motion_cache)
        loss = loss + 0.5 * (loss_e + loss_g)
        loss_dict.update({f"generalist_{k}": v for k, v in generalist_dict.items()})
    else:
        loss = swnet_losses(config, predictions, targets, loss, loss_dict, cls_target_list, *swnet_gt)

    filtered_targets = _filter_multiclass_targets_as_lists(targets, class_names=config.det_class_names)
    gt_motion_traj = filtered_targets["motion_traj"]
    gt_motion_mask = filtered_targets["motion_mask"]
    det_motion_reg_loss, det_motion_cls_loss = det_mlp_motion_loss(
        config, predictions, gt_labels_list, gt_bboxes_list, gt_motion_traj, gt_motion_mask, gt_valid,
        det_assign=det_assign,
    )
    motion_weight = float(config.object_motion_loss_weight) * config.motion_loss_weight
    for l_d in range(len(det_motion_reg_loss)):
        motion_reg_loss = det_motion_reg_loss[l_d] * motion_weight
        motion_cls_loss = det_motion_cls_loss[l_d] * motion_weight
        loss_dict[f'det_motion_reg_{l_d}_loss'] = motion_reg_loss
        loss_dict[f'det_motion_cls_{l_d}_loss'] = motion_cls_loss
        loss += motion_reg_loss + motion_cls_loss

    # ----- IntentGuide meta-action: softmax focal loss, summed over the decoder layers; label -1 is ignored -----
    # meta_action_logits_layers [B,L,5]
    if "meta_action_logits_layers" in predictions and "meta_action" in targets:
        ma_layers = predictions["meta_action_logits_layers"].float()
        ma_label = targets["meta_action"].view(-1).long().to(ma_layers.device)
        ma_valid = ma_label >= 0
        ma_gamma = float(config.intent_guide_focal_gamma)
        ma_loss = 0.0
        for li in range(ma_layers.shape[1]):
            ma_logits = ma_layers[:, li]
            # an all-ignored batch would make cross_entropy NaN
            if not ma_valid.any():
                li_loss = ma_logits.sum() * 0.0
            else:
                ma_ce = F.cross_entropy(ma_logits[ma_valid], ma_label[ma_valid], reduction="none")
                li_loss = softmax_focal(ma_ce, ma_gamma).mean()
            li_loss = li_loss * config.intent_guide_loss_weight
            loss_dict[f'meta_action_loss_l{li}'] = li_loss
            loss_dict[f'meta_action_acc_l{li}'] = ((ma_logits.argmax(-1) == ma_label) & ma_valid).sum().float() / ma_valid.sum().clamp(min=1)
            ma_loss = ma_loss + li_loss
        loss_dict['meta_action_loss'] = ma_loss
        loss_dict['meta_action_acc'] = ((ma_logits.argmax(-1) == ma_label) & ma_valid).sum().float() / ma_valid.sum().clamp(min=1)
        loss = loss + ma_loss

    loss_dict['loss'] = loss
    return loss_dict


# ---------------------------------------------------------------------------
# Detection loss (group DETR)
# ---------------------------------------------------------------------------
def _agent_loss_single_updated_multi_class_group_acc(
    pred_states, pred_logits, gt_states, gt_valid, config
):
    """Hungarian detection loss of one decoder layer, averaged over the DETR groups -> (cls, box, velocity,
    acceleration losses, {group_index: per-sample (pos_inds, pos_gt_inds, keep)})."""

    group_assign = {}


    total_vel_loss=0
    total_acc_loss=0

    total_ce_loss=0
    total_l1_loss=0

    num_query_per_group = config.num_bounding_boxes

    for group_index in range(config.group_detr):
        
        group_query_start = group_index * num_query_per_group
        group_query_end = (group_index+1) * num_query_per_group

        group_cls_scores = pred_logits[..., group_query_start:group_query_end, :]
        group_bbox_preds = pred_states[..., group_query_start:group_query_end, :]

        (labels, label_weights, bbox_targets, bbox_weights,
         num_total_pos, group_assign[group_index]) = _batched_det_targets_3d(
            group_cls_scores, group_bbox_preds, gt_valid, gt_states)

        group_bbox_preds = group_bbox_preds.reshape(-1, group_bbox_preds.size(-1))

        # pred: (x, y, logl, logw, sin, cos, z, logh)
        pred_ = group_bbox_preds[:, [0, 1, 4, 5, 2, 3, 6, 7]]

        gt_xy = bbox_targets[:, [0, 1]]
        gt_lw = bbox_targets[:, [3, 4]]
        gt_yaw = bbox_targets[:, 2:3]
        gt_sin = gt_yaw.sin()
        gt_cos = gt_yaw.cos()
        gt_z = bbox_targets[:, 5:6]
        gt_h = bbox_targets[:, 6:7]

        gt_ = torch.cat([gt_xy, gt_lw, gt_sin, gt_cos, gt_z, gt_h], dim=-1)
        # normalize sizes to log space (l, w, h)
        gt_[..., 2:3] = gt_[..., 2:3].log()
        gt_[..., 3:4] = gt_[..., 3:4].log()
        gt_[..., 7:8] = gt_[..., 7:8].log()
        

        isnotnan = torch.isfinite(gt_).all(dim=-1)

        l1_loss = F.l1_loss(pred_[isnotnan, :], gt_[isnotnan, :], reduction="none")

        l1_loss = l1_loss.sum(-1) * bbox_weights[isnotnan][:, 0]
        l1_loss = l1_loss.sum() / (bbox_weights[isnotnan][:, 0].sum() + 1e-6)

        pred_vel = group_bbox_preds[:, -4:-2]
        gt_vel = bbox_targets[:, -4:-2]

        # NaN velocity / acceleration GT = unknown, not supervised
        vel_valid = isnotnan & torch.isfinite(gt_vel).all(dim=-1)
        vel_loss = F.l1_loss(pred_vel[vel_valid, :], gt_vel[vel_valid, :], reduction="none")
        vel_loss = vel_loss.sum(-1) * bbox_weights[vel_valid][:, 0]
        vel_loss = vel_loss.sum() / (bbox_weights[vel_valid][:, 0].sum() + 1e-6)

        total_vel_loss += vel_loss / config.group_detr
        
        pred_acc = group_bbox_preds[:, -2:]
        gt_acc = bbox_targets[:, -2:]
        acc_valid = isnotnan & torch.isfinite(gt_acc).all(dim=-1)
        if acc_valid.any():
            acc_loss = F.l1_loss(pred_acc[acc_valid, :], gt_acc[acc_valid, :], reduction="none")
            acc_loss = acc_loss.sum(-1) * bbox_weights[acc_valid][:, 0]
            acc_loss = acc_loss.sum() / (bbox_weights[acc_valid][:, 0].sum() + 1e-6)
        else:
            acc_loss = pred_acc.new_zeros(())
        total_acc_loss += acc_loss / config.group_detr

        # classification: per-class sigmoid focal loss, [Nq, K]; unmatched queries (label -1) get all-zero targets
        logits_all = group_cls_scores.reshape(-1, group_cls_scores.size(-1))
        C_total = logits_all.size(-1)
        K_fg = C_total
        logits_fg = logits_all[:, :K_fg]  # [Nq, K]

        targets_fg = torch.zeros_like(logits_fg)
        fg_mask = (labels >= 0)
        if fg_mask.any():
            targets_fg[fg_mask] = F.one_hot(labels[fg_mask].long().clamp_max(K_fg - 1), num_classes=K_fg).to(targets_fg.dtype)

        gamma = 2.0
        alpha = 0.25
        eps = 1e-7

        # summed over queries and classes, divided by the number of matched queries
        ce_per_class = binary_focal_with_logits(logits_fg, targets_fg, alpha=alpha, gamma=gamma)  # [Nq, K]

        cls_avg_factor = num_total_pos * 1.0
        
        cls_avg_factor = max(cls_avg_factor, 1)

        ce_loss = (ce_per_class).sum() / (cls_avg_factor + eps)

        l1_loss = torch.nan_to_num(l1_loss)
        ce_loss = torch.nan_to_num(ce_loss)

        total_l1_loss += l1_loss / config.group_detr
        total_ce_loss += ce_loss / config.group_detr

    return total_ce_loss, total_l1_loss, total_vel_loss, total_acc_loss, group_assign


def _batched_det_targets_3d(cls_scores, bbox_preds, gt_labels_list, gt_bboxes_list):
    """Detection Hungarian targets of a whole (layer, group) batch: one device-to-host copy of all costs, a scipy solve
    per sample, one host-to-device copy of the matches.

    Returns the batch-concatenated (labels, label_weights, bbox_targets, bbox_weights), num_total_pos, and per sample
    (pos_inds, pos_gt_inds, keep): pos_gt_inds index the class-filtered GT, keep is that filter's index (None = all
    GT kept).
    """
    B, Q = bbox_preds.shape[:2]
    num_classes = cls_scores.size(-1)
    device = bbox_preds.device
    sizes = [int(g.shape[0]) for g in gt_labels_list]

    # class filter decided on the CPU from one copy (no per-sample sync)
    labels_cpu = torch.cat(gt_labels_list).cpu() if sum(sizes) else torch.zeros(0, dtype=torch.long)
    keeps, gls, gbs, start = [], [], [], 0
    for b in range(B):
        lc = labels_cpu[start:start + sizes[b]]
        start += sizes[b]
        ok = (lc >= 0) & (lc < num_classes)
        if bool(ok.all()):
            keeps.append(None)
            gls.append(gt_labels_list[b]); gbs.append(gt_bboxes_list[b])
        else:
            keep = torch.nonzero(ok, as_tuple=False).squeeze(-1).to(device)
            keeps.append(keep)
            gls.append(gt_labels_list[b][keep]); gbs.append(gt_bboxes_list[b][keep])

    costs, shapes = [], []
    for b in range(B):
        if gls[b].shape[0] == 0 or Q == 0:
            continue
        cls_cost = _focal_cost_multiclass(gls[b], cls_scores[b], alpha=0.25, gamma=2.0)
        reg_cost = _l1_cost_single_updated_3d(gbs[b], bbox_preds[b], gls[b] >= 0)
        cost = torch.nan_to_num(cls_cost * 2.0 + reg_cost * 0.25, nan=1e6, posinf=1e6, neginf=1e6)
        costs.append(cost.detach().reshape(-1)); shapes.append((b, tuple(cost.shape)))
    flat = torch.cat(costs).cpu() if costs else None

    gt_offsets = [0]
    for g in gls:
        gt_offsets.append(gt_offsets[-1] + int(g.shape[0]))
    rows_l, cols_l, spans, pos = [], [], {}, 0
    for b, shp in shapes:
        numel = shp[0] * shp[1]
        r, c = linear_sum_assignment(flat[pos:pos + numel].view(shp))
        pos += numel
        order = np.argsort(r, kind="stable")
        spans[b] = (sum(len(x) for x in rows_l), len(r))
        rows_l.append(r[order]); cols_l.append(c[order])
    if rows_l:
        local = torch.from_numpy(np.stack([np.concatenate(rows_l), np.concatenate(cols_l)])).long().to(device)
    else:
        local = torch.zeros(2, 0, dtype=torch.long, device=device)

    gt_l = torch.cat(gls) if gls else gt_labels_list[0]
    gt_b = torch.cat(gbs) if gbs else gt_bboxes_list[0]
    gt_c = gt_b.shape[-1]
    flat_preds = bbox_preds.reshape(B * Q, bbox_preds.shape[-1])
    labels = torch.full((B * Q,), -1, dtype=torch.long, device=device)
    label_weights = gt_b.new_ones(B * Q)
    bbox_targets = torch.zeros_like(flat_preds)[..., :gt_c]
    bbox_weights = torch.zeros_like(flat_preds)

    assign = []
    row_g, col_g = [], []
    for b in range(B):
        if b in spans:
            s, n = spans[b]
            pos_inds, pos_gt = local[0, s:s + n], local[1, s:s + n]
            row_g.append(pos_inds + b * Q); col_g.append(pos_gt + gt_offsets[b])
        else:
            pos_inds = pos_gt = local.new_zeros(0)
        assign.append((pos_inds, pos_gt, keeps[b]))
    num_total_pos = sum(n for _, n in spans.values())
    if num_total_pos > 0:
        rg, cg = torch.cat(row_g), torch.cat(col_g)
        labels[rg] = gt_l[cg].to(labels)
        bbox_targets[rg] = gt_b[cg][..., :gt_c].to(bbox_targets.dtype)
        bbox_weights[rg] = 1.0
    return labels, label_weights, bbox_targets, bbox_weights, num_total_pos, assign

# ---------------------------------------------------------------------------
# Object motion losses
# ---------------------------------------------------------------------------
def motion_loss(config, predictions, gt_labels_list, gt_bboxes_list, gt_motion_traj, gt_motion_mask, gt_valid, cls_target_list,
                cache=None):
    """Motion loss of the planning set's object motion (every SWNet layer + its input), matched to the GT through the
    last detection layer. cache: the first call stores the matching and targets, later calls (the generalist pass,
    same detection outputs and GT) reuse them."""

    num_bounding_boxes = config.num_bounding_boxes

    l_d = config.detection_decoder['num_layers'] - 1
    num_batches = predictions['agent_labels_0'].shape[0]
    agent_labels = predictions[f'agent_labels_{l_d}']
    agent_states = predictions[f'agent_states_{l_d}']  # [B, N, ...] (assumes agent-local x,y are the first two dims)


    agent_labels = agent_labels[:, :num_bounding_boxes] # first det group
    agent_states = agent_states[:, :num_bounding_boxes] # first det group

    # the motion GT of the valid GT boxes the matching uses
    gt_motion_traj = [gt_motion_traj[b][gt_valid[b]] for b in range(num_batches)]
    gt_motion_mask = [gt_motion_mask[b][gt_valid[b]] for b in range(num_batches)]

    # training: the input-level motion in the world of the GT anchor (cls_target_list[0])
    if predictions['training']:
        idx_src = cls_target_list[0]
        b_idcs = torch.arange(len(idx_src), device=idx_src.device).long()
        pred_motion_traj = predictions['agent_motion_traj_0'][b_idcs, :, :, idx_src]
    else:
        pred_motion_traj = predictions['agent_motion_traj_0']
    if cache is not None and "targets" in cache:
        (labels_list, label_weights_list, traj_targets_list, traj_weights_list,
        pos_inds, neg_inds, traj_masks_list, assign_result) = cache["targets"]
    else:
        (labels_list, label_weights_list, traj_targets_list, traj_weights_list,
        pos_inds, neg_inds, traj_masks_list, assign_result) = multi_apply(
            _get_motion_target_single,
            agent_labels, agent_states,
            gt_labels_list, gt_bboxes_list,
            gt_motion_traj,
            gt_motion_mask,
            pred_motion_traj
        )
        if cache is not None:
            cache["targets"] = (labels_list, label_weights_list, traj_targets_list, traj_weights_list,
                                pos_inds, neg_inds, traj_masks_list, assign_result)
    motion_layers = config.swnet_num_layers + 1 
    if predictions['training']:
        all_pred_trajs = [predictions[f'agent_motion_traj_{l_d}'] for l_d in range(motion_layers)]
    else:
        all_pred_trajs = [predictions[f'agent_motion_traj_{l_d}'][:,:,:,None] for l_d in range(motion_layers)]
    # per-mode classification logits ([B,N,M,K] train / [B,N,M] eval)
    all_pred_traj_scores = [predictions[f'agent_motion_cls_{l_d}'] for l_d in range(motion_layers)]
            
    all_traj_targets_list = [traj_targets_list for l_d in range(motion_layers)]
    all_traj_masks_list = [traj_masks_list for l_d in range(motion_layers)]
    all_config = [config for _ in range(motion_layers)]

    agent_filtering_mask = predictions['agent_valid_mask']
    agent_filtering_masks = [agent_filtering_mask for l_d in range(motion_layers)]

    reg_losses, cls_losses = multi_apply(
        _motion_loss_single,
        all_pred_trajs, all_pred_traj_scores,
        all_traj_targets_list, all_traj_masks_list,
        all_config, agent_filtering_masks,
    )

    return reg_losses, cls_losses, assign_result

def _motion_loss_single(pred_trajs, pred_traj_scores, traj_targets_list, traj_masks_list,
                        config, agent_filtering_mask):
    traj_targets = torch.stack(traj_targets_list, 0)         # [B, N, T+1, D]
    traj_masks   = torch.stack(traj_masks_list, 0)[:, :, 1:] # [B, N, T]
    traj_targets = (traj_targets - traj_targets[:, :, 0:1])[:, :, 1:]  # [B, N, T, D]

    bs, num_agent, mode, n_anchor, ts, d = pred_trajs.shape
    traj_targets = traj_targets[:,:,None].repeat(1,1,n_anchor,1,1)
    traj_masks = traj_masks[:,:,None].repeat(1,1,n_anchor,1)

    # winner-take-all over the M modes, one winner per (agent, world): pred_trajs [B,N,M,K,T,D], traj_targets
    # [B,N,K,T,D]
    diff = torch.linalg.norm(traj_targets.unsqueeze(2)[..., :2] - pred_trajs[..., :2], dim=-1)  # [B,N,M,K,T]
    diff = diff * traj_masks.unsqueeze(2)
    mode_idx = torch.argmin(diff.mean(-1), dim=2)                                           # [B,N,K]
    gidx = mode_idx[:, :, None, :, None, None].expand(-1, -1, 1, n_anchor, ts, d)
    best_reg = torch.gather(pred_trajs, 2, gidx).squeeze(2)                                     # [B,N,K,T,D]

    reg_loss_raw = F.l1_loss(best_reg, traj_targets, reduction='none')    # [B,N,K,T,D]
    reg_loss_per_agent = (reg_loss_raw * traj_masks[..., None]).sum(-1)       # [B,N,K,T]            
    reg_loss = reg_loss_per_agent

    if agent_filtering_mask is not None:
        reg_loss = reg_loss * agent_filtering_mask[..., None]
        reg_loss = reg_loss.sum() / ((traj_masks * agent_filtering_mask[..., None]).sum() + 1e-6)
    else:
        reg_loss = reg_loss.sum() / (traj_masks.sum() + 1e-6)

    # mode classification: softmax focal loss towards the WTA winner
    gamma = 2.0
    alpha = 0.25
    valid_traj_mask = (traj_masks.reshape(traj_masks.shape[0], traj_masks.shape[1], -1).sum(-1) > 0)  # [B,N]
    cls_valid_mask = valid_traj_mask
    if agent_filtering_mask is not None:
        cls_agent_mask = (agent_filtering_mask > 0).any(dim=-1) if agent_filtering_mask.dim() > 2 else (agent_filtering_mask > 0)
        cls_valid_mask = cls_valid_mask & cls_agent_mask
    if pred_traj_scores.dim() == 4:
        # per-mode classification: scores [B,N,M,K], target = the WTA winner mode_idx [B,N,K]
        scores_bmnk = pred_traj_scores.permute(0, 2, 1, 3)                                # [B,M,N,K]
        tgt = mode_idx                                                                    # [B,N,K]
        ce = F.cross_entropy(scores_bmnk, tgt, reduction='none')                          # [B,N,K]
        focal_loss = softmax_focal(ce, gamma, alpha)
        cval = traj_masks[..., 0]                                                         # [B,N,K]
        if agent_filtering_mask is not None:
            cval = cval * agent_filtering_mask
        cls_loss = (focal_loss * cval.float()).sum() / cval.float().sum().clamp(min=1e-6)
    else:
        # 3-D scores [B,N,M] (det-MLP motion; SWNet at eval): K is 1, squeeze it from mode_idx [B,N,1]
        if mode_idx.dim() == 3 and mode_idx.shape[-1] == 1:
            mode_idx = mode_idx[..., 0]
        ce_loss = F.cross_entropy(pred_traj_scores.transpose(1, 2), mode_idx, reduction='none')  # [B,N]
        focal_loss = softmax_focal(ce_loss, gamma, alpha)  # [B,N]
        cls_loss = (focal_loss * cls_valid_mask.float()).sum() / cls_valid_mask.float().sum().clamp(min=1e-6)

    return reg_loss, cls_loss


def _get_motion_target_single(cls_score, bbox_pred, gt_labels, gt_bboxes, gt_motion_traj, gt_motion_mask, pred_motion_traj):

    num_bboxes = bbox_pred.size(0)

    def assign(bbox_pred, cls_pred, gt_bboxes, gt_labels):
        num_gts, num_bboxes = gt_bboxes.size(0), bbox_pred.size(0)
        assigned_gt_inds = bbox_pred.new_full((num_bboxes, ), -1, dtype=torch.long)
        assigned_labels = bbox_pred.new_full((num_bboxes, ), -1, dtype=torch.long)
        if num_gts == 0 or num_bboxes == 0:
            if num_gts == 0:
                assigned_gt_inds[:] = 0
            return AssignResult(
                num_gts, assigned_gt_inds, None, labels=assigned_labels)
        
        cls_cost = _focal_cost_multiclass(gt_labels, cls_pred, alpha=0.25, gamma=2.0)  # [Nq, Ng]
        reg_cost = _l1_cost_single_updated_3d(gt_bboxes, bbox_pred, gt_labels >= 0)
    
        cost = cls_cost * 2.0 + reg_cost * 0.25
        
        cost = torch.nan_to_num(cost, nan=1e6, posinf=1e6, neginf=1e6)
        cost = cost.detach().cpu()
        matched_row_inds, matched_col_inds = linear_sum_assignment(cost)
        matched_row_inds = torch.from_numpy(matched_row_inds).to(bbox_pred.device)
        matched_col_inds = torch.from_numpy(matched_col_inds).to(bbox_pred.device)

        assigned_gt_inds[:] = 0
        assigned_gt_inds[matched_row_inds] = matched_col_inds + 1
        assigned_labels[matched_row_inds] = gt_labels[matched_col_inds].to(assigned_labels)
        return AssignResult(num_gts, assigned_gt_inds, None, labels=assigned_labels)
    
    assign_result = assign(bbox_pred, cls_score, gt_bboxes, gt_labels)

    pos_inds = torch.nonzero(assign_result.gt_inds > 0, as_tuple=False).squeeze(-1).unique()
    neg_inds = torch.nonzero(assign_result.gt_inds == 0, as_tuple=False).squeeze(-1).unique()
    gt_flags = pred_motion_traj.new_zeros(pred_motion_traj.shape[0], dtype=torch.uint8)

    sampling_result = SamplingResult(pos_inds, neg_inds, pred_motion_traj, gt_motion_traj, assign_result, gt_flags)
    sampling_result_mask = SamplingResult(pos_inds, neg_inds, pred_motion_traj, gt_motion_mask, assign_result, gt_flags)

    pos_inds = sampling_result.pos_inds
    neg_inds = sampling_result.neg_inds

    labels = gt_motion_traj.new_full((num_bboxes,), 0, dtype=torch.long)
    labels[pos_inds] = gt_labels[sampling_result.pos_assigned_gt_inds].to(labels)
    label_weights = gt_motion_traj.new_ones(num_bboxes)

    # trajectory targets: T+1 poses, the first is the current one
    n_ag, n_mode, n_fut, n_att = pred_motion_traj.shape
    traj_targets = torch.zeros(n_ag, n_fut+1, n_att).to(sampling_result.pos_gt_bboxes)
    traj_masks = torch.zeros(n_ag, n_fut+1).to(sampling_result_mask.pos_gt_bboxes)
    traj_weights = torch.zeros(n_ag, n_fut+1, n_att)
    traj_weights[pos_inds] = 1.0

    if pos_inds.shape[0] != 0:
        traj_targets[pos_inds] = sampling_result.pos_gt_bboxes
        traj_masks[pos_inds] = sampling_result_mask.pos_gt_bboxes
    return (labels, label_weights, traj_targets, traj_weights, pos_inds, neg_inds, traj_masks, assign_result)


def det_mlp_motion_loss(config, predictions, gt_labels_list, gt_bboxes_list, gt_motion_traj, gt_motion_mask, gt_valid,
                        det_assign):
    """Motion loss of the detection-decoder motion head, per detection layer, on the detection loss's matching
    (det_assign: per layer {group_index: per-sample (pos_inds, pos_gt_inds, keep)}). Training averages all DETR
    groups, like the detection loss."""
    num_layers = int(config.detection_decoder['num_layers'])
    num_bounding_boxes = int(config.num_bounding_boxes)
    num_batches = predictions['agent_labels_0'].shape[0]
    training_flag = predictions.get('training', True)
    if torch.is_tensor(training_flag):
        training = bool(training_flag.detach().cpu().item())
    else:
        training = bool(training_flag)
    num_groups = int(config.group_detr) if training else 1

    gt_motion_traj = [gt_motion_traj[b][gt_valid[b]] for b in range(num_batches)]
    gt_motion_mask = [gt_motion_mask[b][gt_valid[b]] for b in range(num_batches)]

    reg_losses = []
    cls_losses = []
    for l_d in range(num_layers):
        layer_reg = predictions[f'agent_states_{l_d}'].new_zeros(())
        layer_cls = predictions[f'agent_states_{l_d}'].new_zeros(())
        pred_motion = predictions[f'det_agent_motion_traj_{l_d}']
        if pred_motion.dim() == 5:
            pred_motion = pred_motion.unsqueeze(3)
        pred_score = predictions[f'det_agent_motion_cls_{l_d}']     # [B,N,M]

        for group_index in range(num_groups):
            group_start = group_index * num_bounding_boxes
            group_end = group_start + num_bounding_boxes
            group_motion_preds = pred_motion[:, group_start:group_end]
            group_scores = pred_score[:, group_start:group_end]

            traj_targets_list, traj_masks_list = _det_mlp_motion_targets_from_assign(
                gt_motion_traj, gt_motion_mask,
                group_motion_preds, det_assign[l_d][group_index],
            )
            reg_loss, cls_loss = _motion_loss_single(
                group_motion_preds, group_scores,
                traj_targets_list, traj_masks_list,
                config, None,
            )
            layer_reg = layer_reg + reg_loss / max(num_groups, 1)
            layer_cls = layer_cls + cls_loss / max(num_groups, 1)

        reg_losses.append(layer_reg)
        cls_losses.append(layer_cls)

    return reg_losses, cls_losses


def _det_mlp_motion_targets_from_assign(gt_motion_traj, gt_motion_mask, motion_preds, assign):
    """traj_targets / traj_masks of the matched det queries, built from the given per-sample
    (pos_inds, pos_gt_inds, keep) detection assignment."""
    traj_targets_list, traj_masks_list = [], []
    for b, (pos_inds, pos_gt_inds, keep) in enumerate(assign):
        pred_motion_traj = motion_preds[b]
        traj, mask = gt_motion_traj[b], gt_motion_mask[b]
        if keep is not None:
            traj, mask = traj[keep], mask[keep]
        n_ag, n_mode, n_anchor, n_fut, n_att = pred_motion_traj.shape
        traj_targets = pred_motion_traj.new_zeros(n_ag, n_fut + 1, n_att)
        traj_masks = pred_motion_traj.new_zeros(n_ag, n_fut + 1)
        if pos_inds.numel() > 0:
            target = traj[pos_gt_inds].to(traj_targets)
            m = mask[pos_gt_inds].to(traj_masks)
            if target.shape[1] != n_fut + 1:
                target = target[:, :n_fut + 1]
                m = m[:, :n_fut + 1]
            traj_targets[pos_inds, :target.shape[1]] = target
            traj_masks[pos_inds, :m.shape[1]] = m
        traj_targets_list.append(traj_targets); traj_masks_list.append(traj_masks)
    return traj_targets_list, traj_masks_list


def _filter_multiclass_targets_as_lists(
    targets: Dict[str, torch.Tensor],
    class_names: List[str],
) -> Dict[str, torch.Tensor]:
    """motion_traj / motion_mask with every agent but the vehicles, pedestrians and traffic cones masked out."""
    keep_names = {'vehicle', 'pedestrian', 'bicycle'}

    # The ids are looked up in the 7 target classes (NaviDriveTargetBuilder.CLASSES), but ObjectNameFilter
    # (preprocess) has already remapped agent_labels to det_class_names and dropped the bicycles: ids 0, 1, 2 are
    # vehicle, pedestrian and traffic_cone, so the motion of vehicles, pedestrians and traffic cones is supervised
    TARGET_CLASSES = ('vehicle', 'pedestrian', 'bicycle', 'traffic_cone', 'czone_sign', 'barrier', 'generic_object')
    label_indices = [i for i, name in enumerate(TARGET_CLASSES) if name in keep_names]  # [0, 1, 2]

    dev = targets['agent_labels'].device
    keep_vals = torch.tensor(label_indices, device=dev)
    
    is_keep_mask = torch.isin(targets['agent_labels'], keep_vals)
    to_remove_mask = ~is_keep_mask  # (B, Q)

    out = {}
    # removed agents: the current pose at every step, motion_mask False
    numeric_keys = ['motion_traj']
    for key in numeric_keys:
        if key in targets:
            t0 = targets['motion_traj'][:, :, 0:1, :]
            fill = t0.expand_as(targets['motion_traj'])
            to_remove_mask_expand = to_remove_mask[:, :, None, None]
            out[key] = torch.where(to_remove_mask_expand, fill, targets[key].clone())

    if 'motion_mask' in targets:
        out['motion_mask'] = targets['motion_mask'].clone()
        out['motion_mask'][to_remove_mask] = False

    return out
