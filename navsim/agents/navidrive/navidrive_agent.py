"""NaviDrive agent (navsim AbstractAgent): builds NaviDriveModel from NaviDriveConfig and provides the loss, the
Safety Guardrail training GT and the optimizer."""

from typing import Any, List, Dict, Optional, Union
import os

import torch
import torch.optim as optim
import pytorch_lightning as pl
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

from navsim.agents.abstract_agent import AbstractAgent
from navsim.agents.navidrive.navidrive_callback import NaviDriveCallback
from navsim.agents.navidrive.navidrive_config import NaviDriveConfig
from navsim.agents.navidrive.navidrive_features import NaviDriveFeatureBuilder, NaviDriveTargetBuilder
from navsim.agents.navidrive.navidrive_loss import navidrive_loss
from navsim.agents.navidrive.navidrive_model import NaviDriveModel
from navsim.agents.navidrive.modules.scheduler import WarmupCosLR
from navsim.common.dataclasses import SensorConfig
from navsim.planning.training.abstract_feature_target_builder import (
    AbstractFeatureBuilder,
    AbstractTargetBuilder,
)


class NaviDriveAgent(AbstractAgent):

    # -----------------------------------------------------------------------
    # 1. Initialization
    # -----------------------------------------------------------------------

    def __init__(
        self,
        config: NaviDriveConfig,
        lr: float = 1e-4,
        trajectory_sampling: TrajectorySampling = TrajectorySampling(
            time_horizon=4, interval_length=0.5
        ),
    ):
        super().__init__(trajectory_sampling)

        self._trajectory_sampling = trajectory_sampling
        self._config = config
        self._lr = lr

        # sensor history frames: num_input_frames=3 -> [1, 2, 3]
        self.include_history = list(range(4 - config.num_input_frames, 4, 1))
        self._model_built = False

    def _ensure_model(self):
        """Build NaviDriveModel on first use; dataset caching needs only the feature / target builders."""
        if self._model_built:
            return
        self.model = NaviDriveModel(self._config)
        self._model_built = True

    # -----------------------------------------------------------------------
    # 2. AbstractAgent interface implementation
    # -----------------------------------------------------------------------

    def name(self) -> str:
        return self.__class__.__name__

    def initialize(self) -> None:
        """Nothing to load here: run_evaluation.py loads the trained weights from its ckpt_path."""

    def get_sensor_config(self) -> SensorConfig:
        return SensorConfig.build_all_sensors(include=self.include_history)

    def get_target_builders(self) -> List[AbstractTargetBuilder]:
        return [NaviDriveTargetBuilder(config=self._config)]

    def get_feature_builders(self) -> List[AbstractFeatureBuilder]:
        return [NaviDriveFeatureBuilder(config=self._config)]

    def forward(
        self,
        features: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        self._ensure_model()
        if self.training:
            # BatchNorm running stats before this forward: a non-finite forward writes NaN into them (GradScaler
            # only guards the weights), and compute_loss restores them when it skips that step.
            self._bn_snapshot = [(b, b.detach().clone()) for m in self.model.modules()
                                 if isinstance(m, torch.nn.modules.batchnorm._BatchNorm) and m.track_running_stats
                                 for b in (m.running_mean, m.running_var) if b is not None]
        return self.model(features, targets=targets)

    def compute_loss(
        self,
        features: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor],
        predictions: Dict[str, torch.Tensor],
        test_traj_save=False,
        current_epoch: Optional[int] = None,
    ) -> torch.Tensor:
        if self.training:
            skip = self._nonfinite_step_loss(predictions)
            if skip is not None:
                return skip
            # Safety Guardrail GT (train only): PDM sub-scores of the final expert and generalist trajectories,
            # scored as one 2B batch; without the GT keys (validation) the loss skips the guardrail terms.
            plan_key = f"plan_traj_{self._config.swnet_num_layers - 1}"
            B = predictions[plan_key].shape[0]
            tg = {**targets, "scene_frame_token": list(targets["scene_frame_token"]) * 2}
            scores = self._compute_safety_target_scores(
                tg, torch.cat([predictions[plan_key], predictions[plan_key + "_generalist"]]).detach())
            targets["safety_target_scores"], targets["safety_target_scores_generalist"] = scores[:B], scores[B:]
            for k in ("pwnc_gt", "twdac_gt"):
                targets[k], targets[k + "_generalist"] = tg[k][:B], tg[k][B:]
        return navidrive_loss(targets, predictions, self._config)

    def _nonfinite_step_loss(self, predictions):
        """None for a normal step. If a train forward produced NaN/inf predictions (the safety-GT PDM simulation and
        the Hungarian matchers raise on them), a loss that is NaN on every trainable parameter: DDP all-reduces NaN
        grads to every rank and GradScaler drops the step as for an fp16 overflow (hence run_training requires
        precision 16-mixed). The BatchNorm running stats are restored from the snapshot taken in forward()."""
        plan_key = f"plan_traj_{self._config.swnet_num_layers - 1}"
        checks = []
        for k, v in predictions.items():
            if torch.is_tensor(v) and v.is_floating_point():
                # plan trajectories feed the PDM sim: any inf is fatal there; elsewhere only NaN
                strict = k in (plan_key, plan_key + "_generalist", "trajectory")
                checks.append(torch.isfinite(v).all() if strict else ~torch.isnan(v).any())
        # some predictions live on the CPU: gather the flags on one device for a single sync
        dev = predictions[plan_key].device if torch.is_tensor(predictions.get(plan_key)) else checks[0].device \
            if checks else "cpu"
        if not checks or bool(torch.stack([c.to(dev) for c in checks]).all()):
            self._nonfinite_streak = 0
            return None
        self._nonfinite_streak = getattr(self, "_nonfinite_streak", 0) + 1
        for b, snap in getattr(self, "_bn_snapshot", []):
            b.copy_(snap)
        bad = [k for k, v in predictions.items() if torch.is_tensor(v) and v.is_floating_point()
               and not bool(torch.isfinite(v).all())]
        rank = int(os.environ.get("LOCAL_RANK", 0))
        print(f"[nonfinite-skip] rank={rank} streak={self._nonfinite_streak} non-finite predictions: {bad[:8]}",
              flush=True)
        limit = 20
        if self._nonfinite_streak > limit:
            raise RuntimeError(f"{self._nonfinite_streak} consecutive train steps with non-finite predictions "
                               f"(limit {limit}): the model itself has diverged")
        params = [p for p in self.parameters() if p.requires_grad]
        loss = torch.stack([(p * 0).sum().float() for p in params]).sum() * float("nan")
        return {"loss": loss, "nonfinite_skip": torch.ones((), device=loss.device)}

    def _ensure_safety_target_scorer(self):
        """Lazy Ray CPU pool + train metric cache loader for safety-score GT.
        Local imports keep dataset caching free of ray/model dependencies."""
        if getattr(self, "_safety_target_ready", False):
            return
        from pathlib import Path
        from navsim.common.dataloader import MetricCacheLoader
        from navsim.planning.utils.multithreading.worker_ray_no_torch import RayDistributedNoTorch
        cache_path = self._config.safety_target_metric_cache_path
        assert cache_path, ("the Safety Guardrail targets require safety_target_metric_cache_path "
                            "(output of run_train_metric_caching.py)")
        self._safety_metric_cache_paths = MetricCacheLoader(Path(cache_path)).metric_cache_paths
        for extra in [p for p in str(self._config.safety_target_metric_cache_extra_paths or "").split(",") if p]:
            self._safety_metric_cache_paths.update(MetricCacheLoader(Path(extra)).metric_cache_paths)
        self._safety_worker = RayDistributedNoTorch(threads_per_node=self._config.safety_target_ray_threads)
        assert self._config.safety_target_blob_dir, (
            "safety-score GT requires safety_target_blob_dir (static_blob.py output dir)")
        self._safety_target_ready = True

    def _compute_safety_target_scores(self, targets: Dict[str, Any], proposals: torch.Tensor) -> torch.Tensor:
        """proposals: (B,K,T,3) detached -> (B,K,9) EPDMS sub-score GT [NC, DAC, EP, TTC, comfort, DDC, TLC, LK,
        final]. The Ray workers run the LQR simulation, comfort and TLC per token (gpu_prep); the other sub-scores
        and the pwnc / twdac GT are scored on the GPU from the token blobs (gpu_scorer).
        Also stashes targets['pwnc_gt'] (per-b list of K {token_id: [pose]}) and targets['twdac_gt']
        (per-b list of K off-road-pose-index lists)."""
        self._ensure_safety_target_scorer()
        import numpy as np
        from nuplan.planning.utils.multithreading.worker_utils import worker_map
        from navsim.agents.navidrive.safety_targets import gpu_scorer
        from navsim.agents.navidrive.safety_targets.gpu_prep import get_sim_states
        from navsim.agents.navidrive.safety_targets.static_blob import load_batch

        tokens = [str(t) for t in targets["scene_frame_token"]]
        data_points = [
            {"token": self._safety_metric_cache_paths[t], "poses": p}
            for t, p in zip(tokens, proposals.float().cpu().numpy())
        ]
        sim_res = worker_map(self._safety_worker, get_sim_states, data_points)
        sim = np.stack([r["sim"] for r in sim_res])
        comfort = np.stack([r["comfort"] for r in sim_res])
        tlc = np.stack([r["tlc"] for r in sim_res])

        extra = [p for p in str(self._config.safety_target_blob_extra_dirs or "").split(",") if p]
        static = load_batch([self._config.safety_target_blob_dir] + extra if extra else self._config.safety_target_blob_dir, tokens)
        # column order of targets["safety_target_scores"] (navidrive_loss.swnet_losses)
        keys = ["no_at_fault_collisions", "drivable_area_compliance", "ego_progress",
                "time_to_collision_within_bound", "comfort", "driving_direction_compliance",
                "traffic_light_compliance", "lane_keeping", "score"]
        n = len(tokens)

        def _slice(value, i, c):
            # polys is a ragged per-token list; both it and the per-token arrays are chunked
            per_token = isinstance(value, list) or (isinstance(value, np.ndarray) and value.ndim >= 1)
            if per_token and len(value) == n:
                return value[i:i + c]
            return value

        chunk = int(self._config.safety_target_gpu_chunk)
        scores, pair_gt, twdac_gt = [], [], []
        # 16-mixed autocast is on in training; the scorer's geometry must stay fp32/fp64
        with torch.autocast(device_type=proposals.device.type, enabled=False):
            for i in range(0, n, chunk):
                out = gpu_scorer.score(
                    {k: _slice(v, i, chunk) for k, v in static.items()}, sim[i:i + chunk],
                    comfort[i:i + chunk], tlc[i:i + chunk], proposals.shape[2], device=str(proposals.device))
                scores.append(torch.stack([out[k] for k in keys], -1))
                pair_gt += out["pair_gt"]
                twdac_gt += out["twdac_gt"]
        targets["pwnc_gt"] = pair_gt
        targets["twdac_gt"] = twdac_gt
        return torch.cat(scores, 0).float().to(proposals.device)

    def get_training_callbacks(self) -> List[pl.Callback]:
        return [NaviDriveCallback(self._config)]

    # -----------------------------------------------------------------------
    # 3. Optimizer / Scheduler
    # -----------------------------------------------------------------------

    def get_optimizers(self) -> Dict[str, Union[Optimizer, LRScheduler]]:
        """AdamW with per-pattern lr multipliers (opt_paramwise_cfg) + warmup-cosine lr schedule."""
        self._ensure_model()
        paramwise_cfg = self._config.opt_paramwise_cfg
        params = []
        pgs = [[] for _ in paramwise_cfg['name']]

        for k, v in self.model.named_parameters():
            in_param_group = True
            for i, (pattern, pg_cfg) in enumerate(paramwise_cfg['name'].items()):
                if pattern in k:
                    pgs[i].append(v)
                    in_param_group = False
            if in_param_group:
                params.append(v)

        # an empty group would silently train its module at the base lr
        for names, pg in zip(paramwise_cfg['name'], pgs):
            if not pg:
                raise ValueError(
                    f"opt_paramwise_cfg pattern {names!r} matched 0 parameters — check it "
                    f"against model.named_parameters() (substring match on the full name)")

        optimizer = optim.AdamW(lr=self._lr, weight_decay=self._config.weight_decay, params=params)

        # WarmupCosLR sets the lr of every group to the schedule value times the group's 'lr_scale' (= lr_mult)
        for pg in optimizer.param_groups:
            pg.setdefault('lr_scale', 1.0)
        for pg, (_, pg_cfg) in zip(pgs, paramwise_cfg['name'].items()):
            cfg = {'lr_scale': 1.0}
            if 'lr_mult' in pg_cfg:
                cfg['lr'] = self._lr * pg_cfg['lr_mult']
                cfg['lr_scale'] = float(pg_cfg['lr_mult'])
            optimizer.add_param_group({'params': pg, **cfg})

        scheduler = WarmupCosLR(
            optimizer=optimizer,
            lr=self._lr,
            min_lr=1e-6,
            epochs=self._config.scheduler_epoch,
            warmup_epochs=self._config.warmup_epochs,
        )

        # lr of each group after the scheduler's initial step
        for i, g in enumerate(optimizer.param_groups):
            print(f"[optim] group{i}: n_params={len(g['params'])} lr={g['lr']:.6e} "
                  f"lr_scale={g.get('lr_scale', '<absent>')}", flush=True)

        return {'optimizer': optimizer, 'lr_scheduler': scheduler}
