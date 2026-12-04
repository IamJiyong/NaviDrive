from typing import Dict
import torch
import torch.nn as nn
from mmengine.config import ConfigDict
from mmcv.cnn import Linear
from navsim.agents.navidrive.navidrive_features import BoundingBox2DIndex
from navsim.agents.navidrive.navidrive_config import NaviDriveConfig
from navsim.agents.navidrive.modules.blocks import _get_clones
from navsim.agents.navidrive.modules.intent_expert import IntentExpert, select_expert
from navsim.agents.navidrive.modules.intent_guide import IntentGuide
from navsim.agents.navidrive.modules.scene_encoder.detection import DetectionTransformer, decode_xyz_only
from navsim.agents.navidrive.modules.scene_encoder.object_motion import ObjectMotionHead, ObjectMotionSceneRefiner
from navsim.agents.navidrive.modules.scene_encoder.perception_heads import BEVSegmentationHead, perception_projection
from navsim.agents.navidrive.modules.scene_encoder.scene_encoder import SceneEncoder


class NaviDriveModel(nn.Module):
    """NaviDrive: Scene Encoder -> IntentGuide -> IntentExpert (SWNet experts) -> Safety Guardrail.

    scene_encoder = the Scene Encoder up to the fused BEV, sd_map_encoder / sd_map_cross_attn = its SD-map raster
    encoder and cross-attention, det_* / object_motion_* / bev_semantic_head / bev_drivable_area_head / occ_* = its
    perception heads, intent_guide = IntentGuide, intent_expert = IntentExpert (+ the Safety Guardrail)."""

    def __init__(self, config: NaviDriveConfig):
        super().__init__()
        self._num_det_queries = config.num_bounding_boxes * config.group_detr
        self._config = config
        dim = config.tf_d_model
        
        # #########################################################################
        # Scene Encoder and perception heads
        # #########################################################################
        self.scene_encoder = SceneEncoder(config)

        # --- BEV projection for each perception heads ---
        self.proj_det = perception_projection(config, dim)
        self.proj_seg = perception_projection(config, dim)
        self.proj_occ = perception_projection(config, dim)
        self.proj_drivable_area = perception_projection(config)
            
        # --- Object Detection ---
        self.det_query_emb = nn.Embedding(self._num_det_queries, dim)
        self.det_query_upsample = nn.Linear(dim, dim * 2)
            
        detection_decoder_cfg = ConfigDict(config.detection_decoder)  
        # Group-DETR: the query self-attention runs within the group_detr query groups
        for attn_cfg in detection_decoder_cfg.transformerlayers.attn_cfgs:
            if attn_cfg.type == "GroupMultiheadAttention":
                attn_cfg.group = config.group_detr
        PE_cfg = ConfigDict(config.positional_encoding)  
        self.detection_head = DetectionTransformer(
            decoder=detection_decoder_cfg, positional_encoding=PE_cfg)
        det_layers = self.detection_head.decoder.num_layers
        cls_branch = []
        for _ in range(config.num_reg_fcs):
            cls_branch.extend([Linear(dim, dim), nn.LayerNorm(dim), nn.ReLU(inplace=True)])
        cls_branch.append(Linear(dim, len(config.det_class_names)))
        self.det_cls_branches = _get_clones(nn.Sequential(*cls_branch), det_layers)

        num_agent_attr = BoundingBox2DIndex.size()
        num_agent_attr += 7 # yaw as (sin, cos) + (z, h, vel_x, vel_y, acc_x, acc_y)
        
        reg_branch = []
        for _ in range(config.num_reg_fcs):
            reg_branch.extend([Linear(dim, dim), nn.ReLU()])
        reg_branch.append(Linear(dim, num_agent_attr))
        self.det_reg_branches = _get_clones(nn.Sequential(*reg_branch), det_layers)

        # --- Object motion head: per detection layer, the detached detection query cross-attends the scene tokens
        # (refined once by a shared self-attention); M reg MLPs + mode scores; the refined query feeds IntentExpert.
        _scene_head = ObjectMotionHead(
            dim,
            int(config.object_motion_num_heads),
            int(config.object_motion_ffn_dim),
            int(config.num_motion_mode),
            int(config.num_pose),
            float(config.object_motion_dropout),
        )
        self.object_motion_head = _get_clones(_scene_head, det_layers)
        self.object_motion_refiner = ObjectMotionSceneRefiner(
            dim,
            int(config.object_motion_num_heads),
            int(config.object_motion_ffn_dim),
            int(config.object_motion_scene_self_attn_layers),
            float(config.object_motion_dropout),
        )

        # --- BEV Segmentation ---
        self.bev_semantic_head = BEVSegmentationHead(
                in_channels=config.bev_features_channels,
                num_classes=config.num_bev_classes,
                bev_height_res=config.lidar_resolution_height // 2,
                bev_width_res=config.lidar_resolution_width,
            )

        self.bev_drivable_area_head = BEVSegmentationHead(
            in_channels=config.bev_features_channels,
            num_classes=4,
            bev_height_res=config.lidar_resolution_height // 2,
            bev_width_res=config.lidar_resolution_width,
        )

        # --- Occupancy Prediction ---
        self.occ_head = nn.Sequential(
                            nn.ConvTranspose2d(config.bev_features_channels, config.bev_features_channels, kernel_size=3, stride=2, padding=1, output_padding=1),
                            nn.BatchNorm2d(config.bev_features_channels),
                            nn.ReLU(),
                            nn.Conv2d(config.bev_features_channels,config.bev_features_channels,kernel_size=3, stride=1, padding=1),
                        )
        self.occ_predictor = nn.Sequential(
            nn.Linear(config.bev_features_channels, config.bev_features_channels * 2),
            nn.Softplus(),
            nn.Linear(config.bev_features_channels * 2, config.occ_num_classes * config.occ_d)
        )

        # #########################################################################
        # IntentExpert (SWNet planning sets + Safety Guardrail) and IntentGuide
        # #########################################################################
        self.intent_expert = IntentExpert(config)

        self._init_sd_map(config)
        self.intent_guide = IntentGuide(config)

    def _forward_intent_guide(self, bev_feature, route_cl, route_cl_mask, output):
        # IntentGuide cross-attends the fused BEV + its own encoding of the route centerline (fp32)
        with torch.autocast("cuda", enabled=False):
            ma_logits = self.intent_guide(bev_feature.float(), route_cl.float(), route_cl_mask)  # [L,B,5]
        output["meta_action_logits"] = ma_logits[-1]                                    # last layer (eval)
        output["meta_action_logits_layers"] = ma_logits.transpose(0, 1)                   # [B,L,5] (loss)

    def _init_sd_map(self, config):
        from navsim.agents.navidrive.modules.scene_encoder.sd_map_encoder import SDMapCrossAttention, SDMapRasterEncoder

        if config.bev_decoder_blocks[-1] != config.tf_d_model:
            raise ValueError("the SD-map cross-attention requires obtain_bev channels (bev_decoder_blocks[-1]) == tf_d_model")
        if any(config.pc_range[i] != config.map_pc_range[i] for i in (0, 1, 3, 4)):
            raise ValueError("the SD-map cross-attention requires matching pc_range / map_pc_range x/y extents")
        pc = config.pc_range
        # Grid (Y, X) at the BEV resolution: bev_h cells along y, bev_w along x.
        self.sd_map_encoder = SDMapRasterEncoder(
            pc_range=(pc[0], pc[1], pc[3], pc[4]), grid_h=config.bev_h, grid_w=config.bev_w,
            dmodel=config.tf_d_model)
        self.sd_map_cross_attn = SDMapCrossAttention(
            channels=config.tf_d_model, num_heads=config.sd_map_attn_num_heads,
            num_points=config.sd_map_attn_num_points, dropout=config.sd_map_attn_dropout)

    def _sd_map_transform(self, sd_frame, batch_size: int):
        """BEV -> BEV callable for the Scene Encoder: the current-frame SD map, rasterised and cross-attended."""
        from navsim.agents.navidrive.modules.scene_encoder.sd_map_encoder import (
            augment_ways, sd_frame_route_flags, sd_frame_to_ways)

        cfg = self._config
        device = self.sd_map_cross_attn.query_norms[0].weight.device
        ways, road_types = sd_frame_to_ways(sd_frame, batch_size, device)
        routes = sd_frame_route_flags(sd_frame, batch_size, device)
        # training: one torch.rand draw per step, then augment_ways' draws when it applies; keep this order, it fixes
        # every later draw of the RNG stream. The draw is per batch, and every DDP rank (same seed) draws the same value
        if self.training and torch.rand(1).item() < float(cfg.sd_map_aug_prob):
            ways, road_types, routes = augment_ways(
                ways, road_types, drop_rate=float(cfg.sd_map_aug_drop_rate),
                offset_std=float(cfg.sd_map_aug_offset_std), angle_std=float(cfg.sd_map_aug_angle_std),
                routes=routes)
        raster_grid = self.sd_map_encoder(ways, road_types, routes)
        return lambda bev: self.sd_map_cross_attn(bev, raster_grid)

    # =========================================================================
    # Main forward
    # =========================================================================

    def forward(self, features: Dict[str, torch.Tensor], targets: Dict[str, torch.Tensor]=None) -> Dict[str, torch.Tensor]:
        # the route targets (route_index.py) are an input, at evaluation too: the model was never trained without them
        if targets is None or "route_centerline" not in targets:
            raise KeyError("NaviDrive needs targets['route_centerline'] / ['route_centerline_mask'] (the route targets "
                           "of the dataset cache, from route_index)")
        # --- A. Scene Encoder ---
        camera_feature = features["camera_feature"]
        # cached images are uint8; convert to [0,1] float on the GPU
        if camera_feature.dtype == torch.uint8:
            camera_feature = camera_feature.float() / 255.0
        status_feature = features["status_feature"]
        batch_size = status_feature.shape[0]
        device = status_feature.device

        img_metas = {
            'ego_poses': features["ego_poses"],
            'status_feature': status_feature,
            'extrinsics': features["extrinsics"],
            'intrinsics': features["intrinsics"],
        }

        if "sd_map" not in features:
            raise KeyError("the feature cache has no 'sd_map' (rebuild the feature cache)")
        sd_frames = features["sd_map"]
        if len(sd_frames) != camera_feature.shape[1]:
            raise ValueError("SD map frame order/length must match the camera input window")

        bev_feature = self.scene_encoder(
            camera_feature, img_metas,
            current_bev_transform=self._sd_map_transform(sd_frames[-1], batch_size))

        output: Dict[str, torch.Tensor] = {}

        # --- B. Perception heads, IntentGuide ---
        outputs_coord, output_coord_sigmoid = self._forward_perception(bev_feature, batch_size, output)
        route_cl = targets["route_centerline"].to(device)
        route_cl_mask = targets["route_centerline_mask"].to(device)
        # IntentGuide runs before the planner (its argmax picks the eval planning set)
        self._forward_intent_guide(bev_feature, route_cl, route_cl_mask, output)
        # --- C. IntentExpert ---
        if self.training:
            # train: the GT label picks the expert (only it gets the plan supervision; the generalist runs too)
            expert_index = targets["meta_action"].to(device).long().view(-1)
            assert bool((expert_index >= 0).all()), (
                "GT meta_action -1 (token not in meta_action_label_path) in a training step")
        else:
            # eval: the IntentGuide argmax picks the expert; samples whose meta-action confidence C is below the
            # threshold fall back to the generalist (index -1)
            expert_index, confidence, fallback = select_expert(
                output["meta_action_logits"], self._config.intent_expert_confidence_threshold,
                self._config.intent_expert_confidence_norm)
            output["meta_action_confidence"], output["generalist_fallback"] = confidence, fallback
        self.intent_expert(outputs_coord, output_coord_sigmoid, status_feature, output, self.training,
                           self.scene_encoder.last_scene_tokens, route_centerline=route_cl,
                           route_centerline_mask=route_cl_mask, expert_index=expert_index)

        output['training'] = torch.tensor(self.training)
        return output

    # =========================================================================
    # Forward sub-modules
    # =========================================================================

    def _forward_perception(self, bev_feature, batch_size, output):
        # --- Object Detection ---
        det_in = self.proj_det(bev_feature)

        if not self.training:
            idx = torch.arange(0, self._num_det_queries // self._config.group_detr, device=self.det_query_emb.weight.device)
            det_query = self.det_query_emb.weight[None, idx, :].repeat(batch_size, 1, 1)
        else:
            det_query = self.det_query_emb.weight[None, ...].repeat(batch_size, 1, 1)
        det_query = self.det_query_upsample(det_query)

        outputs = self.detection_head(det_in, det_query, self.det_reg_branches, self.det_cls_branches)
        bev_embed, det_query, init_reference, inter_references = outputs
        det_query = det_query.permute(0, 2, 1, 3)  # (num_level, num_query, batch, embed_dim)

        motion_scene_refined = None  # scene tokens refined once, reused across the detection layers
        for lvl in range(det_query.shape[0]):
            reference = init_reference if lvl == 0 else inter_references[lvl - 1]
            outputs_class, outputs_coord, output_coord_sigmoid = decode_xyz_only(
                q_feat=det_query[lvl], reference=reference,
                cls_head=self.det_cls_branches[lvl], reg_head=self.det_reg_branches[lvl],
                grid_cfg=self._config.grid_config, det_box_size_log=not self.training,
            )
            output[f"agent_labels_{lvl}"] = outputs_class
            output[f"agent_states_{lvl}"] = outputs_coord

            # object motion: detection query and position detached; the scene tokens stay attached, so the
            # motion loss also trains the temporal fusion
            if motion_scene_refined is None:
                motion_scene_refined = self.object_motion_refiner(self.scene_encoder.last_scene_tokens)
            motion_pred, motion_score, motion_feat = self.object_motion_head[lvl](
                det_query[lvl].detach(),
                output_coord_sigmoid[..., 0:2].detach(),
                motion_scene_refined,
            )
            output[f"det_agent_motion_cls_{lvl}"] = motion_score          # [B,N,M] per-mode score
            # refined query (post cross-attn/FFN) -> IntentExpert instance_query source
            output[f"det_motion_query_{lvl}"] = motion_feat               # [B,N,C]
            if self.training:
                motion_pred = motion_pred.unsqueeze(3)
            output[f"det_agent_motion_traj_{lvl}"] = motion_pred

        # --- BEV Segmentation ---
        output["bev_semantic_map"] = self.bev_semantic_head(self.proj_seg(bev_feature.float()))
        output['bev_drivable_area_map'] = self.bev_drivable_area_head(self.proj_drivable_area(bev_feature.float()))

        # --- 3D Occupancy Prediction ---
        occ_slice_h = self._config.occ_slice_h
        with torch.autocast("cuda", enabled=False):
            occ_in = self.proj_occ(bev_feature[:, :, :occ_slice_h, :].float())
            occ_pred = self.occ_head(occ_in).permute(0, 2, 3, 1)
            bs, Dx, Dy = occ_pred.shape[:3]
            occ_pred = self.occ_predictor(occ_pred)
            output['occ_pred'] = occ_pred.view(bs, Dx, Dy, self._config.occ_d, self._config.occ_num_classes)

        return outputs_coord, output_coord_sigmoid.detach()
