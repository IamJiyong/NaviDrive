import os
import numpy as np
import torch
import pytorch_lightning as pl
from navsim.agents.navidrive.navidrive_config import NaviDriveConfig
from navsim.agents.navidrive.modules.intent_guide import META_ACTION_NAMES

def scale_iou(gt_wh, pred_wh):
    min_wlh = torch.minimum(gt_wh, pred_wh)
    volume_annotation = torch.prod(gt_wh)
    volume_result = torch.prod(pred_wh)
    intersection = torch.prod(min_wlh)
    union = volume_annotation + volume_result - intersection
    iou = intersection / union
    return iou

def yaw_diff(x, y, period: float = 2 * np.pi) -> float:
    diff = (x - y + period / 2) % period - period / 2
    if diff > np.pi:
        diff = diff - (2 * np.pi)
    return abs(diff)

def cummean_torch(x: torch.Tensor) -> torch.Tensor:
    # cumulative mean ignoring NaN; all NaN -> ones
    if torch.isnan(x).sum() == len(x):
        return torch.ones_like(x)
    x_float = x.float()
    x_no_nan = x_float.clone()
    x_no_nan[torch.isnan(x_no_nan)] = 0.0
    sum_vals = torch.cumsum(x_no_nan, dim=0)
    count_vals = torch.cumsum(~torch.isnan(x), dim=0).float()
    cummean = torch.zeros_like(sum_vals)
    valid = count_vals != 0
    cummean[valid] = sum_vals[valid] / count_vals[valid]
    return cummean

class NaviDriveCallback(pl.Callback):
    """Validation metrics (detection AP / TP errors, object motion, planning L2, meta-action, occupancy and BEV
    segmentation IoU) and, in evaluation, the merged prediction dump."""

    def __init__(self, config: NaviDriveConfig) -> None:
        self._config = config

    def on_validation_epoch_end(
        self, trainer: pl.Trainer, lightning_module: pl.LightningModule
    ) -> None:
        # Ensure sync_dist metrics are reduced on the model device (NCCL cannot all-reduce CPU tensors).
        # This callback builds some metrics from CPU tensors / Python scalars.
        def _safe_callback_log(name, value, *args, **kwargs):
            sync_dist = bool(kwargs.get("sync_dist", False))
            if sync_dist:
                target_device = getattr(lightning_module, "device", None)
                if target_device is None or getattr(target_device, "type", None) == "cpu":
                    if torch.cuda.is_available():
                        target_device = torch.device("cuda", torch.cuda.current_device())
                    else:
                        target_device = torch.device("cpu")

                if isinstance(value, torch.Tensor):
                    value = value.to(target_device)
                    if not value.dtype.is_floating_point:
                        value = value.float()
                else:
                    value = torch.tensor(value, dtype=torch.float32, device=target_device)

                value = torch.nan_to_num(value, nan=0.0, posinf=0.0, neginf=0.0)

            return lightning_module.log(name, value, *args, **kwargs)

        self.log = _safe_callback_log

        # --------------------------
        # helpers
        # --------------------------
        def make_bins_from_config(cfg: NaviDriveConfig):
            # (xmin, xmax, tag)
            if cfg.lidar_min_x >= 0:
                return [
                    (0.0, 32.0, "0_32"),
                    (32.0, 64.0, "32_64"),
                ]
            else:
                return [
                    (-32.0, 0.0, "-32_0"),
                    (0.0, 32.0, "0_32"),
                    (32.0, 64.0, "32_64"),
                ]

        def filter_by_xrange(
            boxes_xywhyaw: torch.Tensor,
            scores: torch.Tensor,
            xmin: float,
            xmax: float,
        ):
            # boxes_xywhyaw [...,5]: [x,y,w,h,yaw]
            xvals = boxes_xywhyaw[..., 0]
            keep = (xvals >= xmin) & (xvals < xmax)
            return boxes_xywhyaw[keep], scores[keep], keep

        def compute_map_fast(
            pred_boxes,
            pred_scores,
            gt_boxes,
            distance_treshold=0.5,
            pred_motion=None,
            pred_motion_cls=None,
            target_motion=None,
            target_motion_mask=None,
            device="cpu",
        ):
            tp_list = []
            fp_list = []

            trans_err_list = []
            scale_err_list = []
            orien_err_list = []
            score_list = []

            minade_list = []
            minfde_list = []
            ade_list = []
            fde_list = []

            scores, indices = torch.sort(pred_scores, descending=True)
            pred_boxes = pred_boxes[indices]

            if pred_motion is not None:
                pred_motion = pred_motion[indices]
                pred_motion_cls = pred_motion_cls[indices] if pred_motion_cls is not None else None

            matched_gt_flags = torch.zeros(
                gt_boxes.size(0), dtype=torch.bool, device=device
            )

            num_preds = pred_boxes.size(0)
            num_gts = gt_boxes.size(0)

            if gt_boxes.numel() == 0:
                for _ in range(num_preds):
                    tp_list.append(0)
                    fp_list.append(1)
                return (
                    tp_list,
                    fp_list,
                    scores,
                    num_gts,
                    trans_err_list,
                    scale_err_list,
                    orien_err_list,
                    score_list,
                    minade_list,
                    minfde_list,
                    ade_list,
                    fde_list,
                )

            # greedy center-distance matching in score order
            distances = torch.norm(
                pred_boxes.float()[:, None, :2] - gt_boxes.float()[None, :, :2],
                dim=-1,
                p=2,
            )
            min_dis, min_idxs = distances.min(dim=1)

            for i in range(num_preds):
                gt_idx = min_idxs[i]
                if min_dis[i] <= distance_treshold and not matched_gt_flags[gt_idx]:
                    tp_list.append(1)
                    fp_list.append(0)
                    trans_err_list.append(min_dis[i])
                    scale_err_list.append(
                        1 - scale_iou(gt_boxes[gt_idx, 2:4], pred_boxes[i, 2:4])
                    )
                    orien_err_list.append(
                        yaw_diff(gt_boxes[gt_idx, 4], pred_boxes[i, 4])
                    )
                    score_list.append(scores[i])
                    matched_gt_flags[gt_idx] = True

                    if (
                        pred_motion is not None
                        and target_motion_mask is not None
                        and target_motion_mask[gt_idx].sum() != 0
                    ):
                        # agent-relative motion -> ego frame
                        cur_pred_motion = (
                            pred_motion[i][..., :2] + pred_boxes[i][None, None, :2]
                        )
                        cur_mode = (
                            pred_motion_cls[i].argmax()
                            if pred_motion_cls is not None
                            else 0
                        )
                        cur_tar_motion = target_motion[gt_idx][..., :2]

                        valid_mask = target_motion_mask[gt_idx]

                        # minADE / minFDE
                        pred_err_all = torch.sqrt(
                            ((cur_pred_motion - cur_tar_motion[None]) ** 2).sum(-1)
                        )  # [num_modes, T]
                        pred_err_all = pred_err_all.permute(1, 0)[valid_mask].permute(
                            1, 0
                        )
                        minade_list.append(pred_err_all.mean(-1).min())
                        minfde_list.append(pred_err_all[:, -1].min())

                        # ADE / FDE of the top-scoring mode
                        pred_err_single = torch.sqrt(
                            (
                                (
                                    cur_pred_motion[cur_mode] - cur_tar_motion
                                ) ** 2
                            )[valid_mask].sum(-1)
                        )
                        ade_list.append(pred_err_single.mean(-1))
                        fde_list.append(pred_err_single[-1])
                else:
                    tp_list.append(0)
                    fp_list.append(1)

            return (
                tp_list,
                fp_list,
                scores,
                num_gts,
                trans_err_list,
                scale_err_list,
                orien_err_list,
                score_list,
                minade_list,
                minfde_list,
                ade_list,
                fde_list,
            )

        # =====================
        # Detection / Motion / Planning eval
        # =====================
        class_names = self._config.det_class_names
        classes_to_eval = [i for i in range(len(class_names))]
        
        all_preds = lightning_module.val_preds
        all_targets = lightning_module.val_gts

        device = lightning_module.device

        mAP_list = []

        # every motion head is evaluated and logged separately (val_prediction/<metric>_<src>); the detection
        # matching is shared
        motion_source_specs = []  # list of (name, traj_key, cls_key_or_None)
        _dl = self._config.detection_layer - 1
        motion_source_specs.append(("detmlp", f"det_agent_motion_traj_{_dl}", f"det_agent_motion_cls_{_dl}"))
        _ml = self._config.swnet_num_layers
        motion_source_specs.append(("swnet", f"agent_motion_traj_{_ml}", f"agent_motion_cls_{_ml}"))
        motion_src_names = [s[0] for s in motion_source_specs]
        motion_metric_collect = {
            name: {"minADE": [], "minFDE": [], "ADE": [], "FDE": []} for name in motion_src_names
        }

        bins = make_bins_from_config(self._config)

        # AP per (class, x-range bin) and per class, collected over the distance thresholds
        bin_mAP_collect = {c: {bname: [] for (_, _, bname) in bins} for c in classes_to_eval}
        ap_per_class_collect = {c: [] for c in classes_to_eval}

        for dis_thresh in [0.25, 0.5, 1.0, 2.0]:
            per_cls_stats = {
                c: {
                    "tp_list": [], "fp_list": [], "score_list": [], "num_gts_list": [],
                    "trans_err_list": [], "scale_err_list": [], "orien_err_list": [], 
                    "tp_score_list": [],
                    # per motion head
                    "motion": {
                        name: {"minade": [], "minfde": [], "ade": [], "fde": []}
                        for name in motion_src_names
                    },

                    # per x-range bin
                    "bins": {
                        bname: {
                            "tp_list": [], "fp_list": [], "score_list": [], "num_gts_list": []
                        }
                        for (_, _, bname) in bins
                    }
                } 
                for c in classes_to_eval
            }

            for i in range(len(all_targets)):
                gt_states_all = all_targets[i]["agent_states"]  # [B,N,7]
                gt_labels_all = all_targets[i]["agent_labels"]  # [B,N]

                layer_num = self._config.detection_layer - 1
                state_key = f"agent_states_{layer_num}"
                label_key = f"agent_labels_{layer_num}"

                all_pred = all_preds[i][state_key]
                sin_yaw = all_pred[..., 2:3]
                cos_yaw = all_pred[..., 3:4]

                yaw = torch.atan2(sin_yaw.float(), cos_yaw.float())

                W = all_pred[..., 4:5]
                H = all_pred[..., 5:6]
                pred_states_all = torch.cat(
                    [all_pred[..., :2], yaw, W, H], dim=-1
                )  # (B,N,5): x,y,yaw,W,H -> later reordered
                pred_logits_all = all_preds[i][label_key]  # (B,N)

                pred_motion_by_src = {}  # name -> (pred_motion_all, pred_motion_cls_all)
                for name, traj_key, cls_key in motion_source_specs:
                    if traj_key in all_preds[i]:
                        pma = all_preds[i][traj_key][..., :5]
                        if pma.dim() == 6 and pma.size(3) == 1:
                            pma = pma.squeeze(3)
                        if cls_key is not None and cls_key in all_preds[i]:
                            pmca = all_preds[i][cls_key]
                        else:
                            pmca = pma.new_zeros(*pma.shape[:3], 1)
                        pred_motion_by_src[name] = (pma, pmca)
                    else:
                        pred_motion_by_src[name] = (None, None)

                target_motion_all = all_targets[i]["motion_traj"][..., 1:, :]
                target_motion_mask_all = all_targets[i]["motion_mask"][..., 1:]

                # agent_states: a [B,N,7] tensor, or a list when the agent count differs between samples
                B = len(gt_states_all) if isinstance(gt_states_all, (list, tuple)) else gt_states_all.shape[0]
                for b in range(B):
                    gt_states = gt_states_all[b]   # [N,7]
                    gt_lbl = gt_labels_all[b]      # [N] class index, -1 invalid

                    gt_in_range = (
                        (gt_states[..., 0] >= self._config.lidar_min_x)
                        & (gt_states[..., 0] <= self._config.lidar_max_x)
                        & (gt_states[..., 1] >= self._config.lidar_min_y)
                        & (gt_states[..., 1] <= self._config.lidar_max_y)
                    )
                    gt_spatial_mask = gt_in_range

                    gt_boxes = torch.stack(
                        [
                            gt_states[..., 0],
                            gt_states[..., 1],
                            gt_states[..., 3],
                            gt_states[..., 4],
                            gt_states[..., 2],
                        ],
                        dim=-1,
                    )

                    pred_states = pred_states_all[b]  # [N,5]
                    pred_logits = pred_logits_all[b]  # [N, K]

                    pred_probs_all = pred_logits.sigmoid()   # [N, K]
                    pred_cls_ids = pred_probs_all.argmax(-1)
                    pred_scores_all = pred_probs_all.max(-1)[0]

                    pred_boxes = torch.stack(
                        [
                            pred_states[..., 0],  # x
                            pred_states[..., 1],  # y
                            pred_states[..., 3],  # w
                            pred_states[..., 4],  # h
                            pred_states[..., 2],  # yaw
                        ],
                        dim=-1,
                    )  # [N,5]

                    pred_x = pred_states[..., 0]
                    pred_y = pred_states[..., 1]
                    pred_in_range = (
                        (pred_x >= self._config.lidar_min_x)
                        & (pred_x <= self._config.lidar_max_x)
                        & (pred_y >= self._config.lidar_min_y)
                        & (pred_y <= self._config.lidar_max_y)
                    )

                    score_thr = 0.1
                    base_keep = (pred_scores_all >= score_thr) & pred_in_range

                    for c in classes_to_eval:

                        gt_mask_c = gt_spatial_mask & (gt_lbl == c)
                        gt_boxes_c = gt_boxes[gt_mask_c]

                        keep_c = base_keep & (pred_cls_ids == c)
                        pred_boxes_c = pred_boxes[keep_c]
                        pred_scores_c = pred_scores_all[keep_c]

                        # --- detection metrics (motion-agnostic): single matching pass ---
                        (
                            tp,
                            fp,
                            scores,
                            num_gts,
                            trans_err,
                            scale_err,
                            orien_err,
                            tp_score,
                            _,
                            _,
                            _,
                            _,
                        ) = compute_map_fast(
                            pred_boxes_c,
                            pred_scores_c,
                            gt_boxes_c,
                            dis_thresh,
                            None,
                            None,
                            None,
                            None,
                            device,
                        )

                        per_cls_stats[c]["tp_list"].append(tp)
                        per_cls_stats[c]["fp_list"].append(fp)
                        per_cls_stats[c]["score_list"].append(scores)
                        per_cls_stats[c]["num_gts_list"].append(num_gts)
                        per_cls_stats[c]["trans_err_list"].append(trans_err)
                        per_cls_stats[c]["scale_err_list"].append(scale_err)
                        per_cls_stats[c]["orien_err_list"].append(orien_err)
                        per_cls_stats[c]["tp_score_list"].append(tp_score)

                        # --- motion metrics per source (same greedy matching, reused) ---
                        target_motion = target_motion_all[b][gt_mask_c]
                        target_motion_mask = target_motion_mask_all[b][gt_mask_c]
                        for name in motion_src_names:
                            pma, pmca = pred_motion_by_src[name]
                            if pma is None:
                                continue
                            pred_traj = pma[b][keep_c]
                            pred_traj_scores = pmca[b][keep_c]
                            (
                                _t, _f, _s, _n, _te, _se, _oe, _ts,
                                minade,
                                minfde,
                                ade,
                                fde,
                            ) = compute_map_fast(
                                pred_boxes_c,
                                pred_scores_c,
                                gt_boxes_c,
                                dis_thresh,
                                pred_traj,
                                pred_traj_scores,
                                target_motion,
                                target_motion_mask,
                                device,
                            )
                            per_cls_stats[c]["motion"][name]["minade"].append(minade)
                            per_cls_stats[c]["motion"][name]["minfde"].append(minfde)
                            per_cls_stats[c]["motion"][name]["ade"].append(ade)
                            per_cls_stats[c]["motion"][name]["fde"].append(fde)

                        # per x-range bin
                        for (xmin, xmax, bname) in bins:
                            gt_boxes_bin, _, _ = filter_by_xrange(
                                gt_boxes_c,
                                torch.ones(len(gt_boxes_c), device=gt_boxes_c.device),
                                xmin,
                                xmax,
                            )
                            pred_boxes_bin, pred_scores_bin, _ = filter_by_xrange(
                                pred_boxes_c, pred_scores_c, xmin, xmax
                            )

                            (
                                tp_b,
                                fp_b,
                                scores_b,
                                num_gts_b,
                                _,
                                _,
                                _,
                                _,
                                _,
                                _,
                                _,
                                _,
                            ) = compute_map_fast(
                                pred_boxes_bin,
                                pred_scores_bin,
                                gt_boxes_bin,
                                dis_thresh,
                                None,
                                None,
                                None,
                                None,
                                device,
                            )

                            per_cls_stats[c]["bins"][bname]["tp_list"].append(tp_b)
                            per_cls_stats[c]["bins"][bname]["fp_list"].append(fp_b)
                            per_cls_stats[c]["bins"][bname]["score_list"].append(scores_b)
                            per_cls_stats[c]["bins"][bname]["num_gts_list"].append(num_gts_b)


            rec_interp = torch.linspace(0, 1, 101, device=device)

            def torch_interp(x_new, x, y):
                if x.numel() == 0 or y.numel() == 0:
                    return torch.zeros_like(x_new)

                x_new = x_new.clamp(min=x[0], max=x[-1])
                idxs = torch.searchsorted(x, x_new, right=True).clamp(
                    max=len(x) - 1
                )
                x0 = x[idxs - 1]
                x1 = x[idxs]
                y0 = y[idxs - 1]
                y1 = y[idxs]
                denom = (x1 - x0)
                denom[denom == 0] = 1e-6
                w = (x_new - x0) / denom
                return y0 + w * (y1 - y0)

            ap_per_class_list_curr = []  # per-class AP at this threshold

            for c in classes_to_eval:
                stats = per_cls_stats[c]

                if len(stats["tp_list"]) > 0:
                    tp_tensor = torch.tensor([x for sub in stats["tp_list"] for x in sub], device=device)
                    fp_tensor = torch.tensor([x for sub in stats["fp_list"] for x in sub], device=device)
                    score_tensor = torch.cat(stats["score_list"]).to(device)
                else:
                    tp_tensor = torch.tensor([], device=device)
                    fp_tensor = torch.tensor([], device=device)
                    score_tensor = torch.tensor([], device=device)
                num_gt = sum(stats["num_gts_list"])

                # --- AP Calculation ---
                if num_gt == 0 or score_tensor.numel() == 0:
                    ap_c = torch.tensor(0.0, device=device)
                    tp_cum = torch.tensor([], device=device)
                else:
                    scores_sorted, indices = torch.sort(score_tensor, descending=True)
                    tp_cum = torch.cumsum(tp_tensor[indices], dim=0)
                    fp_cum = torch.cumsum(fp_tensor[indices], dim=0)
                    prec = tp_cum / (fp_cum + tp_cum + 1e-9)
                    rec = tp_cum / float(num_gt)

                    prec = torch_interp(rec_interp, rec, prec)
                    min_recall, min_precision = 0.1, 0.1
                    prec_clip = prec[round(100 * min_recall) + 1 :] - min_precision
                    prec_clip[prec_clip < 0] = 0

                    if prec_clip.numel() > 0:
                        ap_c = prec_clip.mean() / (1.0 - min_precision)
                    else:
                        ap_c = torch.tensor(0.0, device=device)

                ap_per_class_list_curr.append(ap_c)
                ap_per_class_collect[c].append(ap_c)
                self.log(
                    f"val_detection/AP_{class_names[c]}_{dis_thresh}",
                    ap_c,
                    on_epoch=True,
                    prog_bar=True,
                    sync_dist=True,
                )

                # --- TP Errors (mATE, mASE, mAOE) ---
                trans_err_tensor = torch.tensor([x for sub in stats["trans_err_list"] for x in sub], device=device)
                scale_err_tensor = torch.tensor([x for sub in stats["scale_err_list"] for x in sub], device=device)
                orien_err_tensor = torch.tensor([x for sub in stats["orien_err_list"] for x in sub], device=device)

                # score at each recall level (scores_sorted / rec of the AP block)
                if num_gt > 0 and score_tensor.numel() > 0:
                    conf = torch_interp(rec_interp, rec, scores_sorted)
                else:
                    conf = torch.zeros_like(rec_interp)

                if len(stats["tp_score_list"]) > 0:
                    tp_score_flat = [x for sub in stats["tp_score_list"] for x in sub]
                    if len(tp_score_flat) > 0:
                        if isinstance(tp_score_flat[0], torch.Tensor):
                            tp_score_tensor = torch.stack(tp_score_flat).to(device)
                        else:
                            tp_score_tensor = torch.tensor(tp_score_flat, device=device)
                    else:
                        tp_score_tensor = torch.tensor([], device=device)
                else:
                    tp_score_tensor = torch.tensor([], device=device)

                for tag, tp_err_tensor in [("mATE", trans_err_tensor), ("mASE", scale_err_tensor), ("mAOE", orien_err_tensor)]:
                    if tp_score_tensor.numel() > 0 and tp_err_tensor.numel() > 0:
                        tp_scores_sorted, tp_idx_sorted = torch.sort(tp_score_tensor, descending=True)
                        tp_err_sorted = tp_err_tensor[tp_idx_sorted]

                        tmp = cummean_torch(tp_err_sorted)
                        tp_err_interp = torch_interp(conf.flip(0), tp_scores_sorted.flip(0), tmp.flip(0)).flip(0)
                        first_ind = round(100 * min_recall) + 1
                        nonzero_indices = tp_scores_sorted.nonzero()
                        if len(nonzero_indices) > 0:
                            last_ind = nonzero_indices[-1][0]
                            if last_ind < first_ind:
                                final_err = 1.0
                            else:
                                final_err = float(tp_err_interp[first_ind : last_ind + 1].mean())
                        else:
                            final_err = 1.0
                    else:
                        final_err = 1.0

                    self.log(
                        f"val_tp_err/{tag}_{class_names[c]}_{dis_thresh}",
                        final_err,
                        on_epoch=True,
                        prog_bar=True,
                        sync_dist=True,
                    )

                # Per-source motion metrics (detection TP gating is shared via tp_cum).
                for name in motion_src_names:
                    msrc = stats["motion"][name]
                    if tp_cum.numel() == 0 or tp_cum[-1] == 0:
                        minade_val = torch.tensor(0.0, device=device)
                        minfde_val = torch.tensor(0.0, device=device)
                        ade_val = torch.tensor(0.0, device=device)
                        fde_val = torch.tensor(0.0, device=device)
                        has_vals = False
                    else:
                        minade_tensor = torch.tensor([x for sub in msrc["minade"] for x in sub], device=device)
                        minfde_tensor = torch.tensor([x for sub in msrc["minfde"] for x in sub], device=device)
                        ade_tensor = torch.tensor([x for sub in msrc["ade"] for x in sub], device=device)
                        fde_tensor = torch.tensor([x for sub in msrc["fde"] for x in sub], device=device)
                        has_vals = minade_tensor.numel() > 0
                        minade_val = minade_tensor.sum() / tp_cum[-1]
                        minfde_val = minfde_tensor.sum() / tp_cum[-1]
                        ade_val = ade_tensor.sum() / tp_cum[-1]
                        fde_val = fde_tensor.sum() / tp_cum[-1]

                    self.log(f"val_prediction/minade_{name}_{class_names[c]}_{dis_thresh}", minade_val, on_epoch=True, prog_bar=False, sync_dist=True)
                    self.log(f"val_prediction/minfde_{name}_{class_names[c]}_{dis_thresh}", minfde_val, on_epoch=True, prog_bar=False, sync_dist=True)
                    self.log(f"val_prediction/ade_{name}_{class_names[c]}_{dis_thresh}", ade_val, on_epoch=True, prog_bar=False, sync_dist=True)
                    self.log(f"val_prediction/fde_{name}_{class_names[c]}_{dis_thresh}", fde_val, on_epoch=True, prog_bar=False, sync_dist=True)
                    if has_vals:
                        motion_metric_collect[name]["minADE"].append(minade_val)
                        motion_metric_collect[name]["minFDE"].append(minfde_val)
                        motion_metric_collect[name]["ADE"].append(ade_val)
                        motion_metric_collect[name]["FDE"].append(fde_val)

                # per x-range bin
                for (_, _, bname) in bins:
                    b_stats = stats['bins'][bname]
                    if len(b_stats["score_list"]) > 0:
                        bin_tp = torch.tensor([x for sub in b_stats["tp_list"] for x in sub], device=device)
                        bin_fp = torch.tensor([x for sub in b_stats["fp_list"] for x in sub], device=device)
                        bin_scores = torch.cat(b_stats["score_list"]).to(device)
                        bin_num_gt = sum(b_stats["num_gts_list"])
                    else:
                        bin_tp = torch.tensor([], device=device)
                        bin_fp = torch.tensor([], device=device)
                        bin_scores = torch.tensor([], device=device)
                        bin_num_gt = 0

                    if bin_num_gt > 0 and bin_scores.numel() > 0:
                        b_scores_sorted, b_idx = torch.sort(bin_scores, descending=True)
                        b_tp_cum = torch.cumsum(bin_tp[b_idx], dim=0)
                        b_fp_cum = torch.cumsum(bin_fp[b_idx], dim=0)
                        b_prec = b_tp_cum / (b_fp_cum + b_tp_cum + 1e-9)
                        b_rec = b_tp_cum / float(bin_num_gt)

                        b_prec = torch_interp(rec_interp, b_rec, b_prec)
                        b_prec_clip = b_prec[round(100 * min_recall) + 1 :] - min_precision
                        b_prec_clip[b_prec_clip < 0] = 0

                        if b_prec_clip.numel() > 0:
                            bin_mAP = b_prec_clip.mean() / (1.0 - min_precision)
                        else:
                            bin_mAP = torch.tensor(0.0, device=device)
                    else:
                        bin_mAP = torch.tensor(0.0, device=device)

                    self.log(
                        f"val_detection/AP_{class_names[c]}_{dis_thresh}_{bname}",
                        bin_mAP,
                        on_epoch=True,
                        prog_bar=False,
                        sync_dist=True,
                    )
                    bin_mAP_collect[c][bname].append(bin_mAP)

            # Macro mAP for current threshold
            if len(ap_per_class_list_curr) > 0:
                mAP_macro = torch.stack(ap_per_class_list_curr).mean()
            else:
                mAP_macro = torch.tensor(0.0, device=device)
            mAP_list.append(mAP_macro)
            self.log(
                f"val_detection/mAP_{dis_thresh}",
                mAP_macro,
                on_epoch=True,
                prog_bar=True,
                sync_dist=True,
            )

        # ────────────────────────────────────────────────────────
        # Final Logging
        # ────────────────────────────────────────────────────────

        # per-class AP (mean over the thresholds) and mAP (mean over the classes)
        avg_ap_per_class = []
        
        for c in classes_to_eval:
            ap_list = ap_per_class_collect[c]

            if len(ap_list) > 0:
                if isinstance(ap_list[0], torch.Tensor):
                    class_ap = torch.stack(ap_list).mean()
                else:
                    class_ap = torch.tensor(ap_list, device=device).mean()
            else:
                class_ap = torch.tensor(0.0, device=device)

            avg_ap_per_class.append(class_ap)

            self.log(
                f"val_detection/AP_{class_names[c]}",
                class_ap,
                on_epoch=True,
                prog_bar=True,
                sync_dist=True,
            )

        if len(avg_ap_per_class) > 0:
            final_map = torch.stack(avg_ap_per_class).mean()
        else:
            final_map = torch.tensor(0.0, device=device)

        self.log(
            "val_detection/mAP",
            final_map,
            on_epoch=True,
            prog_bar=True,
            sync_dist=True,
        )

        def _reduce_motion(metric_values):
            if len(metric_values) > 0:
                return torch.stack(metric_values).mean()
            return torch.tensor(0.0, device=device)

        # Per-source aggregates: val_prediction/<metric>_<src>  (e.g. minADE_detmlp, minADE_swnet)
        for name in motion_src_names:
            for metric_name, metric_values in motion_metric_collect[name].items():
                self.log(
                    f"val_prediction/{metric_name}_{name}",
                    _reduce_motion(metric_values),
                    on_epoch=True,
                    prog_bar=True,
                    sync_dist=True,
                )

        # val_prediction/<metric>: the first source (the detection-decoder motion head)
        if motion_src_names:
            primary = motion_src_names[0]
            for metric_name, metric_values in motion_metric_collect[primary].items():
                self.log(
                    f"val_prediction/{metric_name}",
                    _reduce_motion(metric_values),
                    on_epoch=True,
                    prog_bar=True,
                    sync_dist=True,
                )

        # ────────────────────────────────────────────────────────
        # Per x-range bin AP / mAP
        # ────────────────────────────────────────────────────────
        
        for (_, _, bname) in bins:
            bin_class_aps = []
            
            for c in classes_to_eval:
                thresh_aps = bin_mAP_collect[c][bname]
                
                if len(thresh_aps) > 0:
                    if isinstance(thresh_aps[0], torch.Tensor):
                        val = torch.stack(thresh_aps).mean()
                    else:
                        val = torch.tensor(thresh_aps, device=device).mean()
                else:
                    val = torch.tensor(0.0, device=device)
                
                bin_class_aps.append(val)

                self.log(
                    f"val_detection/AP_{class_names[c]}_{bname}",
                    val,
                    on_epoch=True,
                    prog_bar=False,
                    sync_dist=True,
                )

            if len(bin_class_aps) > 0:
                final_bin_map = torch.stack(bin_class_aps).mean()
            else:
                final_bin_map = torch.tensor(0.0, device=device)

            self.log(
                f"val_detection/mAP_{bname}",
                final_bin_map,
                on_epoch=True,
                prog_bar=False,
                sync_dist=True,
            )

        # Planning metric (plan L2)
        if lightning_module.val_preds and "trajectory" in lightning_module.val_preds[0]:
            plan_l2_err_list = []
            for val_pred, val_gt in zip(
                lightning_module.val_preds, lightning_module.val_gts
            ):
                pred_xy = val_pred["trajectory"][..., :2]
                gt_xy = val_gt["trajectory"][..., :2]
                T = min(pred_xy.shape[1], gt_xy.shape[1])
                pred_xy = pred_xy[:, :T]
                gt_xy = gt_xy[:, :T]

                l2_per_t = torch.norm(gt_xy - pred_xy, dim=2)  # [B,T]
                l2_per_b = l2_per_t.mean(dim=1)  # [B]
                plan_l2_err_list.append(l2_per_b)

            overall_mean = torch.cat(plan_l2_err_list).mean()
            self.log(
                "val_planning/L2_distance",
                overall_mean,
                on_epoch=True,
                prog_bar=True,
                sync_dist=True,
            )

        # Meta-action: confusion counts and top-k hits summed over ranks -> overall acc, top-1/2/3 + per-class recall
        # (label -1 ignored)
        if (lightning_module.val_preds and "meta_action_logits" in lightning_module.val_preds[0]
                and "meta_action" in lightning_module.val_gts[0]):
            logits = torch.cat([p["meta_action_logits"] for p in lightning_module.val_preds]).float()
            pred = logits.argmax(-1)
            gt = torch.cat([g["meta_action"].view(-1) for g in lightning_module.val_gts]).long().to(logits.device)
            keep = gt >= 0
            names = META_ACTION_NAMES
            n = len(names)
            conf = torch.bincount(gt[keep] * n + pred[keep], minlength=n * n).view(n, n).float()
            conf = conf.to(lightning_module.device)
            # rank of the label's logit (0 = highest); top-k hit when rank < k
            rank = (logits[keep] > logits[keep].gather(1, gt[keep, None])).sum(1)
            topk = torch.stack([(rank < k).sum() for k in (1, 2, 3)]).float().to(lightning_module.device)
            if torch.distributed.is_available() and torch.distributed.is_initialized():
                torch.distributed.all_reduce(conf)
                torch.distributed.all_reduce(topk)
            self.log("val_meta_action/acc", conf.diag().sum() / conf.sum().clamp(min=1),
                     on_epoch=True, prog_bar=True, sync_dist=True)
            for k, hit in zip((1, 2, 3), topk):
                self.log(f"val_meta_action/top{k}", hit / conf.sum().clamp(min=1),
                         on_epoch=True, prog_bar=False, sync_dist=True)
            for c, name in enumerate(names):
                if conf[c].sum() > 0:
                    self.log(f"val_meta_action/recall_{name}", conf[c, c] / conf[c].sum(),
                             on_epoch=True, prog_bar=False, sync_dist=True)

        lightning_module.val_preds.clear()
        lightning_module.val_gts.clear()

        # ---------------------------
        # Occupancy mIoU
        # ---------------------------
        if getattr(lightning_module, "val_preds_occ", None) is not None \
           and len(lightning_module.val_preds_occ) != 0:

            num_occ_classes = self._config.occ_num_classes

            # per-class intersection / union
            inter = torch.zeros(num_occ_classes, dtype=torch.float32)
            union = torch.zeros(num_occ_classes, dtype=torch.float32)

            for pred_occ_b, gt_occ_b, vmask_b in zip(
                lightning_module.val_preds_occ,
                lightning_module.val_gts_occ,
                lightning_module.val_occ_valid_masks,
            ):
                # the GT covers the full pc_range, the prediction occ_h rows: crop the GT
                if pred_occ_b.shape != gt_occ_b.shape:
                    slices = tuple(slice(0, p) for p in pred_occ_b.shape)
                    gt_occ_b = gt_occ_b[slices]

                # occ_valid_mask: [B] or [B,1]
                vmask_b = vmask_b.view(-1).bool()

                if pred_occ_b.dim() == 4:
                    # [B,H,W,D]
                    pred_occ_valid = pred_occ_b[vmask_b]
                    gt_occ_valid = gt_occ_b[vmask_b]
                else:
                    # a single sample [H,W,D]
                    if vmask_b.numel() == 1 and vmask_b.item():
                        pred_occ_valid = pred_occ_b.unsqueeze(0)
                        gt_occ_valid = gt_occ_b.unsqueeze(0)
                    else:
                        continue

                if pred_occ_valid.numel() == 0:
                    continue

                # class 0 (empty) is accumulated but left out of the mIoU
                for cls in range(num_occ_classes):
                    pred_c = (pred_occ_valid == cls)
                    gt_c = (gt_occ_valid == cls)
                    inter[cls] += (pred_c & gt_c).sum().float()
                    union[cls] += (pred_c | gt_c).sum().float()

            iou_per_class = torch.full(
                (num_occ_classes,), float("nan")
            )
            valid_union = union > 0
            iou_per_class[valid_union] = inter[valid_union] / union[valid_union]

            if num_occ_classes > 1:
                miou_occ = torch.nanmean(iou_per_class[1:]).to(device)
            else:
                miou_occ = torch.tensor(float("nan")).to(device)

            lightning_module.log(
                "val_occupancy/mIoU_no_empty",
                miou_occ,
                on_epoch=True,
                prog_bar=True,
                sync_dist=True,
            )

            lightning_module.val_preds_occ.clear()
            lightning_module.val_gts_occ.clear()
            lightning_module.val_occ_valid_masks.clear()
            
        # Segmentation mIoU
        if len(lightning_module.val_preds_seg) != 0:
            class_names = [
                "background",
                "road",
                "walkways",
                "centerline",
                "static_objects",
                "vehicles",
                "pedestrians",
            ]
            num_classes = len(class_names)

            bin_ious = {"all": [[] for _ in range(num_classes)]}
            for (_, _, bname) in make_bins_from_config(self._config):
                bin_ious[bname] = [[] for _ in range(num_classes)]

            def crop_seg_rows_for_bin(seg_map: torch.Tensor, xmin: float, xmax: float):
                H = seg_map.shape[-2]
                row_min = int(
                    (xmin - self._config.lidar_min_x)
                    / self._config.bev_pixel_size
                )
                row_max = int(
                    (xmax - self._config.lidar_min_x)
                    / self._config.bev_pixel_size
                )
                row_min = max(row_min, 0)
                row_max = min(row_max, H)
                if row_min >= row_max:
                    return None
                return seg_map[..., row_min:row_max, :]

            for pred_seg, gt_seg in zip(
                lightning_module.val_preds_seg, lightning_module.val_gts_seg
            ):
                pred_seg = pred_seg.to(device)  # [B, H, W] or [H, W]
                gt_seg = gt_seg.to(device).long()

                # whole BEV
                for cls_idx in range(num_classes):
                    inter = ((pred_seg == cls_idx) & (gt_seg == cls_idx)).sum().float()
                    union = ((pred_seg == cls_idx) | (gt_seg == cls_idx)).sum().float()
                    if union == 0:
                        iou_val = torch.tensor(
                            float("nan"), device=gt_seg.device
                        )
                    else:
                        iou_val = inter / union
                    bin_ious["all"][cls_idx].append(iou_val)

                # per x-range bin
                for (xmin, xmax, bname) in make_bins_from_config(self._config):
                    pred_crop = crop_seg_rows_for_bin(pred_seg, xmin, xmax)
                    gt_crop = crop_seg_rows_for_bin(gt_seg, xmin, xmax)
                    if pred_crop is None:
                        continue

                    for cls_idx in range(num_classes):
                        inter = (
                            (pred_crop == cls_idx) & (gt_crop == cls_idx)
                        ).sum().float()
                        union = (
                            (pred_crop == cls_idx) | (gt_crop == cls_idx)
                        ).sum().float()
                        if union == 0:
                            iou_val = torch.tensor(
                                float("nan"), device=gt_seg.device
                            )
                        else:
                            iou_val = inter / union
                        bin_ious[bname][cls_idx].append(iou_val)

            for bname, cls_lists in bin_ious.items():
                class_iou_means = []
                for cls_idx, ious in enumerate(cls_lists):
                    if len(ious) == 0:
                        class_iou_avg = torch.tensor(
                            float("nan"), device=device
                        )
                    else:
                        class_iou_avg = torch.nanmean(torch.stack(ious))
                    self.log(
                        f"val_segmentation/IoU_class_{class_names[cls_idx]}_{bname}",
                        class_iou_avg,
                        on_epoch=True,
                        prog_bar=False,
                        sync_dist=True,
                    )
                    class_iou_means.append(class_iou_avg)

                mIoU_val = torch.nanmean(torch.stack(class_iou_means))
                self.log(
                    f"val_segmentation/mIoU_{bname}",
                    mIoU_val,
                    on_epoch=True,
                    prog_bar=(bname == "all"),
                    sync_dist=True,
                )

        lightning_module.val_preds_seg.clear()
        lightning_module.val_gts_seg.clear()

        # ===================== Prediction save (evaluation) =====================
        if lightning_module.prediction_save_path is not None:
            import pickle
            import torch.distributed as dist

            # merge the per-rank prediction dicts (single process without DDP: just this one)
            ddp = dist.is_available() and dist.is_initialized()
            gathered = [None for _ in range(dist.get_world_size())] if ddp else [lightning_module.test_traj]
            if ddp:
                dist.all_gather_object(gathered, lightning_module.test_traj)

            if not ddp or dist.get_rank() == 0:
                merged_test_traj = {}
                for d in gathered:
                    merged_test_traj.update(d)
                out_path = lightning_module.prediction_save_path
                os.makedirs(os.path.dirname(out_path), exist_ok=True)
                with open(out_path, 'wb') as f:
                    pickle.dump(merged_test_traj, f)
                print(f"Saved merged dict to {out_path}")

        if lightning_module.candidates_save_path is not None:
            import pickle
            import torch.distributed as dist

            ddp = dist.is_available() and dist.is_initialized()
            gathered = [None for _ in range(dist.get_world_size())] if ddp else [lightning_module.test_candidates]
            if ddp:
                dist.all_gather_object(gathered, lightning_module.test_candidates)
            if not ddp or dist.get_rank() == 0:
                merged = {}
                for d in gathered:
                    merged.update(d)
                out_path = lightning_module.candidates_save_path
                os.makedirs(os.path.dirname(out_path), exist_ok=True)
                with open(out_path, 'wb') as f:
                    pickle.dump(merged, f, protocol=pickle.HIGHEST_PROTOCOL)
                print(f"Saved the candidates of {len(merged)} tokens to {out_path}")
