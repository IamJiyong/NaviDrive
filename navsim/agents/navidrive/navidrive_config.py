import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple

from nuplan.common.maps.abstract_map import SemanticMapLayer
from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling


def _data_root_path(rel: str):
    """Default of a released data file under $OPENSCENE_DATA_ROOT (the agent yaml spells it
    ${oc.env:OPENSCENE_DATA_ROOT}/<rel>)."""
    return field(default_factory=lambda: os.path.expandvars(f"$OPENSCENE_DATA_ROOT/{rel}"))


@dataclass
class NaviDriveConfig:
    """NaviDrive configuration. Every field is read by the code; the defaults are the released model."""

    # #########################################################################
    # Inputs, output horizon and BEV grid
    # #########################################################################
    num_cams: int = 3                       # cam_l0, cam_f0, cam_r0
    resize_shape: tuple = (480, 270)        # (W, H) of the resized 1920x1080 images
    crop_offset: tuple = (0, 0)
    image_input_size: tuple = (480, 272)     # (W, H) after bottom padding to a multiple of the ViT patch (16)
    num_input_frames: int = 3               # current frame + 2 past frames (0.5 s apart)
    trajectory_sampling: TrajectorySampling = TrajectorySampling(
        time_horizon=4, interval_length=0.5
    )
    num_pose: int = 8                       # poses per planned / predicted trajectory (4 s at 2 Hz)

    # [min, max, resolution] in metres; front-only 64 m x 64 m BEV
    grid_config: Dict[str, Any] = field(default_factory=lambda: {
        "x": [0, 64, 1.0],
        "y": [-32, 32, 1.0],
        "z": [-3, 5, 8],
        "depth": [1.0, 90.0, 1.0],
        "downsample": 32,
    })
    pc_range: list = field(default_factory=lambda: [0, -32, -5, 64, 32, 3])
    map_pc_range: list = field(default_factory=lambda: [0, -32, -3, 64, 32, 5])   # x / y must match pc_range
    bev_h: int = 64                         # BEV query grid: y-axis cells
    bev_w: int = 64                         # BEV query grid: x-axis cells
    bev_decoder_upsample_scale: int = 1     # BEV feature = (bev_w, bev_h) * scale cells
    # perception range (agents outside are dropped from the GT)
    lidar_min_x: float = 0
    lidar_max_x: float = 64
    lidar_min_y: float = -32
    lidar_max_y: float = 32
    preprocess_lidar_min_x: float = -80     # x origin of the rasterised BEV GT before the crop to pc_range
    lidar_resolution_width: int = 256       # BEV semantic head output width
    lidar_resolution_height: int = 512      # 2 x BEV semantic head output height
    # BEV semantic GT raster
    bev_pixel_width: int = 640
    bev_pixel_height: int = 640
    bev_pixel_size: float = 0.25            # metres per pixel

    # #########################################################################
    # Scene Encoder
    # #########################################################################
    # ----- image backbone: DINOv3 ViT-S/16 + simple feature pyramid -----
    image_backbone_model: str = "vit_small_patch16_dinov3"
    image_backbone_pretrained: bool = True  # load the pretrained ViT weights when the model is built
    image_pyramid_up_levels: int = 1        # pyramid levels above the patch grid
    image_pyramid_down_levels: int = 2      # pyramid levels below the patch grid
    backbone_output_shapes: list = field(default_factory=lambda: [[34, 60], [17, 30], [9, 15], [5, 8]])
    use_neck_feat_indices: list = field(default_factory=lambda: [0, 1, 2, 3])

    # ----- SimpleBEV view transformer -----
    view_transformer_num_z: int = 4         # reference points stacked along Z per BEV query
    view_transformer_topk_cams: int = 8     # cameras per query (>= num_cams: all cameras)
    view_transformer_num_layers: int = 4    # iterative attention layers (Swin W-MSA / SW-MSA pairs)
    view_transformer_num_heads: int = 8
    view_transformer_head_dim: int = 32
    view_transformer_window_size: int = 8   # BEV window self-attention edge (bev_h / bev_w divisible by it)

    # ----- BEV backbone / decoder -----
    tf_d_model: int = 256
    bev_backbone_input_dim: int = 256
    bev_backbone_output_dim: list = field(default_factory=lambda: [256, 512, 1024])
    bev_neck_in_channels: list = field(default_factory=lambda: [256, 512, 1024])
    bev_neck_upsample_strides: list = field(default_factory=lambda: [2, 4, 8])
    bev_neck_out_channels: list = field(default_factory=lambda: [128, 128, 128])
    bev_features_channels: int = 256
    bev_decoder_blocks: list = field(default_factory=lambda: [256])

    # ----- temporal fusion: 4 m scene tokens, RoPE space-time attention over the warped past BEV -----
    scene_token_patch_size: int = 4         # 1 m BEV cells per token edge
    scene_token_dim: int = 256
    scene_token_num_heads: int = 8
    scene_token_ffn_dim: int = 1024
    scene_token_dropout: float = 0.0
    scene_token_status_dim: int = 4         # ego velocity (2) + acceleration (2), AdaLN conditioning
    scene_token_rope_num_blocks: int = 4
    scene_token_rope_spatial_min_wl: float = 2.0     # RoPE wavelengths in token cells
    scene_token_rope_spatial_max_wl: float = 64.0
    scene_token_rope_temporal_t_pairs: int = 4       # head_dim // 2 rotation pairs on the slot axis
    scene_token_rope_temporal_t_min_wl: float = 2.0  # slots
    scene_token_rope_temporal_t_max_wl: float = 6.0
    scene_token_rope_temporal_local: int = 5         # spatial window (cells) of the temporal attention

    # ----- SD map: road-type raster encoder + deformable cross-attention into the current BEV -----
    sd_map_dir: str = _data_root_path("annotations/sd_map")   # OSM assets (osm_raw_<city>.json)
    sd_map_num_points: int = 20             # points per SD polyline
    sd_map_attn_num_heads: int = 8
    sd_map_attn_num_points: int = 8
    sd_map_attn_dropout: float = 0.0
    # training-only SD map augmentation, applied to the whole batch with probability sd_map_aug_prob
    sd_map_aug_prob: float = 0.2
    sd_map_aug_drop_rate: float = 0.9
    sd_map_aug_offset_std: float = 3.0      # metres, one shift per sample
    sd_map_aug_angle_std: float = 5.0       # degrees, rotation about the ego origin

    # #########################################################################
    # Perception heads
    # #########################################################################
    # ----- 3D detection -----
    num_bounding_boxes: int = 600
    det_class_names: List[str] = field(
        default_factory=lambda: ["vehicle", "pedestrian", "traffic_cone", "generic_object"]
    )
    group_detr: int = 5                     # Group-DETR query groups in training (also the self-attention groups)
    detection_decoder: Dict[str, Any] = field(default_factory=lambda: {
        "type": "DetectionTransformerDecoder",
        "num_layers": 4,
        "return_intermediate": True,
        "transformerlayers": {
            "type": "DetrTransformerDecoderLayer",
            "attn_cfgs": [
                {
                    "type": "GroupMultiheadAttention",  # its `group` is set from group_detr
                    "embed_dims": 256,
                    "num_heads": 8,
                    "dropout": 0.1,
                },
                {
                    "type": "CustomMSDeformableAttention_v2",
                    "embed_dims": 256,
                    "num_levels": 1,
                },
            ],
            "feedforward_channels": 1024,
            "ffn_dropout": 0.1,
            "operation_order": [
                "self_attn", "norm", "cross_attn", "norm", "ffn", "norm"
            ],
        },
    })
    positional_encoding: Dict[str, Any] = field(default_factory=lambda: {
        "type": "LearnedPositionalEncoding",
        "num_feats": 128,
        "row_num_embed": 128,           # should >= bev_h * 2
        "col_num_embed": 128,           # should >= bev_w * 2
    })
    num_reg_fcs: int = 2
    detection_layer: int = 4                # decoder layer (1-based) the validation metrics read

    # ----- BEV semantic map -----
    bev_semantic_classes = {
        1: ("polygon", [SemanticMapLayer.LANE, SemanticMapLayer.INTERSECTION]),
        2: ("polygon", [SemanticMapLayer.WALKWAYS]),
        3: ("linestring", [SemanticMapLayer.LANE, SemanticMapLayer.LANE_CONNECTOR]),
        4: (
            "box",
            [
                TrackedObjectType.CZONE_SIGN,
                TrackedObjectType.BARRIER,
                TrackedObjectType.TRAFFIC_CONE,
                TrackedObjectType.GENERIC_OBJECT,
            ],
        ),
        5: ("box", [TrackedObjectType.VEHICLE]),
        6: ("box", [TrackedObjectType.PEDESTRIAN]),
    }
    num_bev_classes = 7

    # ----- occupancy -----
    occ_num_classes: int = 18
    occ_h: int = 100
    occ_w: int = 128
    occ_d: int = 16
    occ_slice_h: int = 50                   # rows of the BEV feature fed to the occupancy head

    # ----- object motion head (on the detection queries, scene-token cross-attention) -----
    object_motion_num_heads: int = 8
    object_motion_ffn_dim: int = 1024
    object_motion_dropout: float = 0.0
    object_motion_scene_self_attn_layers: int = 2

    # #########################################################################
    # Route encoding
    # #########################################################################
    # route targets (centerline, mask, SD segment keys) per token of the split being cached; the training and
    # evaluation configs set it to route_index/<train_test_split.name>.npz
    route_index: str = _data_root_path("annotations/route_index/navtest.npz")
    route_num_points: int = 120             # points per route polyline (~1 m apart)

    # #########################################################################
    # IntentGuide: meta-action classifier
    # #########################################################################
    intent_guide_decoder: Dict[str, Any] = field(default_factory=lambda: {
        "type": "TransformerLayerSequence",
        "num_layers": 2,
        "transformerlayers": {
            "type": "IntentGuideLayer",
            "feedforward_channels": 1024,
            "ffn_dropout": 0.1,
            "attn_cfgs": [
                {"type": "RouteCrossAttention", "embed_dims": 256, "num_heads": 8, "dropout": 0.1},
                {"type": "MultiheadAttention", "embed_dims": 256, "num_heads": 8, "dropout": 0.1},
            ],
            "operation_order": ["route_cross_attn", "norm", "scene_cross_attn", "norm", "ffn", "norm"],
        },
    })
    # meta-action label per token (training and validation; every training sample needs one: with the CFN-Aug samples
    # use the label file that covers them); tokens not in it get label -1 (ignored)
    meta_action_label_path: str = _data_root_path("annotations/meta_action/navtrain.pkl")
    meta_action_label_extend_frames: int = 6  # frames (2 Hz) each labelled action is extended backward

    # #########################################################################
    # IntentExpert planner: SWNet, one expert planning set per meta-action + the generalist
    # #########################################################################
    swnet_decoder: Dict[str, Any] = field(default_factory=lambda: {
        "type": "SWNet",
        "num_layers": 2,                    # SWNet layers (swnet_num_layers); also the agent motion outputs
        "return_intermediate": True,
        "transformerlayers": {
            "type": "SWNetLayer",
            "embed_dims": 256,
            "num_frame": 9,
            "feedforward_channels": 1024,
            "ffn_dropout": 0.1,
            "attn_cfgs": [
                {"type": "RoPEGlobalCrossAttention", "embed_dims": 256, "num_heads": 8, "dropout": 0.1,
                 "num_pose": 9, "rope_theta": 100.0, "rope_xy_span": [64.0, 64.0]},
                {"type": "RoPETrajSelfAttention", "embed_dims": 256, "num_heads": 8, "dropout": 0.1,
                 "num_pose": 9, "rope_theta": 100.0, "rope_xy_span": [64.0, 64.0]},
                {"type": "RouteGatedCrossAttention", "embed_dims": 256, "num_heads": 8,
                 "feedforward_channels": 1024, "dropout": 0.0},
            ],
            "operation_order": ["global_cross_attn", "norm", "self_attn", "norm", "route_cross_attn", "ffn", "norm"],
        },
    })
    num_motion_mode: int = 6                # agent motion modes of the object motion head and of SWNet (one to one)
    num_plan_anchor: int = 256              # plan anchor worlds (trajectory_anchors/trajectory_anchors_256.npy)
    plan_input_dim: int = 640               # 40 anchor poses x 16-d sine embedding
    num_filtering_agent: int = 30           # detected agents that enter the planner
    det_filtering_threshold: float = 0.3    # detection score an agent needs to enter the planner
    swnet_patch_kv_self_attn_layers: int = 2   # encoder layers refining the BEV patch K/V
    swnet_patch_kv_register_tokens: int = 64
    # eval: the generalist plans when the meta-action confidence C < threshold (tau), with (paper Eq. 1)
    # C = max(0, 1 - sum_a p_a |l_a - l_a*| / Z); Z = 1.2 gives C = 0 for a uniform distribution over the 5 meta-actions
    intent_expert_confidence_threshold: float = 0.7
    intent_expert_confidence_norm: float = 1.2

    # #########################################################################
    # Safety Guardrail: critic (8 sub-scores + PwNC + TwDAC) and the inference filter
    # #########################################################################
    guardrail_decoder: Dict[str, Any] = field(default_factory=lambda: {
        "type": "SafetyGuardrailDecoder",
        "num_layers": 2,
        "transformerlayers": {
            "type": "SWNetLayer",
            "embed_dims": 256,
            "num_frame": 9,
            "feedforward_channels": 1024,
            "ffn_dropout": 0.1,
            "attn_cfgs": [
                {"type": "RoPEGlobalCrossAttention", "embed_dims": 256, "num_heads": 8, "dropout": 0.1,
                 "num_pose": 9, "rope_theta": 100.0, "rope_xy_span": [64.0, 64.0]},
                {"type": "RoPETrajSelfAttention", "embed_dims": 256, "num_heads": 8, "dropout": 0.1,
                 "num_pose": 9, "rope_theta": 100.0, "rope_xy_span": [64.0, 64.0]},
            ],
            "operation_order": ["global_cross_attn", "norm", "self_attn", "norm", "ffn", "norm"],
        },
    })
    guardrail_score_head_hidden_dim: int = 1024  # per-sub-score MLP head hidden dim
    guardrail_pwnc_head_num_layers: int = 2
    guardrail_pwnc_head_hidden_dim: int = 1024
    guardrail_twdac_head_num_layers: int = 2
    guardrail_twdac_head_hidden_dim: int = 1024
    # inference filter: keep the candidates that pass all four, take the imitation-score argmax among them
    # (no survivor: the filter is dropped for that sample)
    guardrail_nc_threshold: float = 0.92    # min sigmoid(NC logit)
    guardrail_dac_threshold: float = 0.1    # min sigmoid(DAC logit)
    guardrail_pwnc_threshold: float = 0.92  # min no-collision prob, prod over time and agents
    guardrail_twdac_threshold: float = 0.1  # min drivable-area prob, prod over time
    # eval: also output every candidate's selection inputs (output['candidates']) for tools/reselect_inertial.py
    export_candidates: bool = False

    # ----- critic GT (training): PDM simulation per token on a Ray CPU pool, scoring on the GPU -----
    safety_target_metric_cache_path: str = _data_root_path("safety_gt/navtrain_metric_cache")  # train metric cache
    safety_target_blob_dir: str = _data_root_path("safety_gt/navtrain_blob")    # static_blob output (<token>.npz)
    safety_target_metric_cache_extra_paths: str = ""  # comma-separated, for the extra (CFN-Aug) training samples
    safety_target_blob_extra_dirs: str = ""     # comma-separated, for the extra (CFN-Aug) training samples
    safety_target_ray_threads: int = 8
    safety_target_gpu_chunk: int = 4        # tokens per GPU scoring call

    # #########################################################################
    # Losses
    # #########################################################################
    agent_class_weight: float = 5.0         # detection
    agent_box_weight: float = 2.0
    agent_vel_weight: float = 1.0
    agent_acc_weight: float = 1.0
    bev_semantic_weight: float = 14.0
    bev_drivable_area_loss_weight: float = 14.0
    occ_loss_weight: float = 30.0
    motion_loss_weight: float = 1.0         # agent motion (SWNet and object motion head)
    object_motion_loss_weight: float = 1.0  # object motion head, on top of motion_loss_weight
    trajectory_weight: float = 12.0         # planning; multiplies trajectory_cls_weight and trajectory_reg_weight
    trajectory_cls_weight: float = 10.0
    trajectory_reg_weight: float = 8.0
    intent_guide_loss_weight: float = 0.5
    intent_guide_focal_gamma: float = 2.0   # softmax focal loss (1 - p_t)^gamma * CE
    guardrail_score_loss_weight: float = 1.0
    guardrail_pwnc_loss_weight: float = 1.0
    guardrail_twdac_loss_weight: float = 1.0

    # #########################################################################
    # Optimisation and training data
    # #########################################################################
    scheduler_epoch: int = 15               # cosine schedule length (epochs); min lr from then on
    # lr warm-up, stepped per epoch: epoch e < warmup_epochs runs at lr * (e + 1) / warmup_epochs, so 1 means no ramp
    # (epoch 0 at the full lr, the cosine starts at epoch 1)
    warmup_epochs: int = 1
    weight_decay: float = 1e-4
    opt_paramwise_cfg: Dict[str, Any] = field(default_factory=lambda: {
        "name": {
            "image_backbone": {
                "lr_mult": 1.0
            }
        }
    })
    # extra training samples (CFN-Aug): comma-separated dataset cache roots + the token list to take from them
    extra_cache_paths: str = ""
    extra_cache_train_tokens: str = ""

    # #########################################################################
    # Properties
    # #########################################################################
    @property
    def swnet_num_layers(self) -> int:
        return int(self.swnet_decoder["num_layers"])

    @property
    def bev_semantic_frame(self) -> Tuple[int, int]:
        return (self.bev_pixel_height, self.bev_pixel_width)

    @property
    def bev_radius(self) -> float:
        values = [self.lidar_min_x, self.lidar_max_x, self.lidar_min_y, self.lidar_max_y]
        return max([abs(value) for value in values])
