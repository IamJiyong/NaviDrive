import pytorch_lightning as pl

from torch import Tensor
from typing import Dict, Optional, Tuple

from navsim.agents.abstract_agent import AbstractAgent
import torch

class AgentLightningModule(pl.LightningModule):
    """Pytorch lightning wrapper for learnable agent."""

    def __init__(self, agent: AbstractAgent):
        """
        Initialise the lightning module wrapper.
        :param agent: agent interface in NAVSIM
        """
        super().__init__()
        self.agent = agent
        # Ensure model is built for training/inference
        if hasattr(agent, '_ensure_model'):
            agent._ensure_model()
        
        # mAP
        self.val_preds = []
        self.val_gts = []
        
        # mIoU
        self.val_preds_seg = []
        self.val_gts_seg = []

        # occ mIoU
        self.val_preds_occ = []
        self.val_gts_occ = []
        self.val_occ_valid_masks = []

        # Validation trajectories {token: (num_poses, 3)}, collected when prediction_save_path is set (evaluation)
        # and pickled to it by the agent's callback at validation epoch end.
        self.test_traj = {}
        self.prediction_save_path: Optional[str] = None
        # Every candidate's selection inputs {token: {name: array}} (agent.config.export_candidates), pickled to
        # candidates_save_path by the agent's callback (input of tools/reselect_inertial.py).
        self.test_candidates = {}
        self.candidates_save_path: Optional[str] = None

    def _step(self, batch: Tuple[Dict[str, Tensor], Dict[str, Tensor]], logging_prefix: str) -> Tensor:
        """
        Propagates the model forward and backwards and computes/logs losses and metrics.
        :param batch: tuple of dictionaries for feature and target tensors (batched)
        :param logging_prefix: prefix where to log step
        :return: scalar loss
        """
        features, targets = batch 
        prediction = self.agent.forward(features, targets) 
        batch_size = len(targets["trajectory"])
        
        loss_dict = self.agent.compute_loss(features, targets, prediction)

        for k, v in loss_dict.items():
            if v is not None:
                if isinstance(v, torch.Tensor):
                    v = torch.nan_to_num(v.to(self.device), nan=0.0, posinf=0.0, neginf=0.0)
                else:
                    v = torch.tensor(v, device=self.device, dtype=torch.float32)
                    v = torch.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0)
                # Some loss terms are data-dependent and may exist only on a subset of ranks.
                # To prevent DDP collective mismatch/hangs, only synchronize the stable global train loss.
                log_on_step = logging_prefix == "train"
                sync_dist = logging_prefix == "train" and k == "loss"
                self.log(
                    f"{logging_prefix}/{k}",
                    v,
                    on_step=log_on_step,
                    on_epoch=True,
                    prog_bar=True,
                    sync_dist=sync_dist,
                    batch_size=batch_size,
                )
                
        if not self.agent.training:  # Collect per-task metrics during validation (see navidrive_callback.py)
            def detach_reccurent(x, keep_keys=None, to_cpu: bool = False):
                # key filter applies only to the top-level dict; nested dicts are fully preserved
                def _rec(obj, apply_key_filter=False):
                    if isinstance(obj, torch.Tensor):
                        tensor = obj.detach()
                        return tensor.cpu() if to_cpu else tensor
                    elif isinstance(obj, (list, tuple)):
                        return type(obj)(_rec(t, apply_key_filter=False) for t in obj)
                    elif isinstance(obj, dict):
                        out = {}
                        for k, v in obj.items():
                            if apply_key_filter and keep_keys is not None and k not in keep_keys:
                                continue
                            out[k] = _rec(v, apply_key_filter=False)
                        return out
                    return obj
                return _rec(x, apply_key_filter=True)

            det_layer = int(self.agent.model._config.detection_layer) - 1
            motion_layer = int(self.agent.model._config.swnet_num_layers)

            keep_pred_keys = [
                'bev_semantic_map',
                f'agent_labels_{det_layer}',
                f'agent_states_{det_layer}',
                f'agent_motion_traj_{motion_layer}',
                f'agent_motion_cls_{motion_layer}',      # mode scores: ADE / FDE of the top-scoring mode
                f'det_agent_motion_traj_{det_layer}',
                f'det_agent_motion_cls_{det_layer}',
                'trajectory',
                'occ_pred',
                'meta_action_logits',
            ]
            prediction_ = detach_reccurent(prediction, keep_keys=keep_pred_keys, to_cpu=True)
            keep_gt_keys = ['trajectory', 'agent_states', 'agent_labels', 'bev_semantic_map', 'scene_frame_token', 'motion_traj', 'motion_mask',
                            'occ_gt',
                            'occ_valid_mask',
                            'meta_action',
            ]
            targets_ = detach_reccurent(targets, keep_keys=keep_gt_keys, to_cpu=True)
            
            if self.prediction_save_path is not None:
                for i, token in enumerate(features['token']):
                    self.test_traj[token] = prediction_['trajectory'][i].detach().cpu().numpy()
            if self.candidates_save_path is not None and 'candidates' in prediction:
                cand = {k: v.float().cpu().numpy() for k, v in prediction['candidates'].items()}
                for i, token in enumerate(features['token']):
                    self.test_candidates[token] = {k: v[i] for k, v in cand.items()}

            # BEV seg mIoU
            if 'bev_semantic_map' in prediction_:
                self.val_preds_seg.append(prediction_['bev_semantic_map'].argmax(dim=1))  # (B, H, W)
                self.val_gts_seg.append(targets_['bev_semantic_map'])  # (B, H, W)

                _ = prediction_.pop('bev_semantic_map', None)
                _ = targets_.pop('bev_semantic_map', None)
            
            # Occupancy mIoU
            if 'occ_pred' in prediction_:
                self.val_preds_occ.append(prediction_['occ_pred'].softmax(dim=-1).argmax(dim=-1).cpu())
                self.val_gts_occ.append(targets_['occ_gt'].cpu())  # (B, H, W)
                self.val_occ_valid_masks.append(targets_['occ_valid_mask'].cpu())

                # pop occ
                _ = prediction_.pop('occ_pred', None)
                _ = targets_.pop('occ_gt', None)
                _ = targets_.pop('occ_valid_mask', None)

            # mAP
            self.val_preds.append(prediction_)
            self.val_gts.append(targets_)

            del prediction

        return loss_dict['loss']

    def training_step(self, batch: Tuple[Dict[str, Tensor], Dict[str, Tensor]], batch_idx: int) -> Tensor:
        """
        Step called on training samples
        :param batch: tuple of dictionaries for feature and target tensors (batched)
        :param batch_idx: index of batch (ignored)
        :return: scalar loss
        """
        return self._step(batch, "train")

    def validation_step(self, batch: Tuple[Dict[str, Tensor], Dict[str, Tensor]], batch_idx: int):
        """
        Step called on validation samples
        :param batch: tuple of dictionaries for feature and target tensors (batched)
        :param batch_idx: index of batch (ignored)
        :return: scalar loss
        """
        return self._step(batch, "val")

    def configure_optimizers(self):
        """Inherited, see superclass."""
        return self.agent.get_optimizers()
