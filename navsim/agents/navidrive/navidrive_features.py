"""NaviDrive Feature & Target Builders.

Provides NaviDriveFeatureBuilder and NaviDriveTargetBuilder used by the dataset
caching pipeline (run_dataset_caching.py) and the training dataloader
to convert raw sensor data / scene annotations into model-ready tensors.
"""

import copy
from enum import IntEnum
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import numpy.typing as npt
import torch

from shapely import affinity
from shapely.geometry import LineString, Polygon

from nuplan.common.actor_state.oriented_box import OrientedBox
from nuplan.common.actor_state.state_representation import StateSE2
from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType
from nuplan.common.maps.abstract_map import AbstractMap, SemanticMapLayer

from navsim.agents.navidrive.navidrive_config import NaviDriveConfig
from navsim.agents.navidrive.route_index import route_targets
from navsim.agents.navidrive.sd_map_features import build_sd_map_frames, sd_map_cache_suffix
from navsim.agents.navidrive.safety_targets.token_id import token_to_id
from navsim.common.dataclasses import AgentInput, Scene, Annotations
from navsim.common.enums import BoundingBoxIndex, classproperty
from navsim.planning.scenario_builder.navsim_scenario_utils import tracked_object_types
from navsim.planning.training.abstract_feature_target_builder import (
    AbstractFeatureBuilder,
    AbstractTargetBuilder,
)

def select_cam_list(cameras, num_cams: int):
    """The three front cameras (left, front, right)."""
    if num_cams != 3:
        raise ValueError(f"Unsupported num_cams: {num_cams}. Only the 3 front cameras are supported.")
    return [cameras.cam_l0, cameras.cam_f0, cameras.cam_r0]


# ===========================================================================
# NaviDriveFeatureBuilder
# ===========================================================================

class NaviDriveFeatureBuilder(AbstractFeatureBuilder):
    """Input feature builder for NaviDrive.

    Converts raw sensor data (cameras, lidar, ego status) into tensors
    that are stored in the dataset cache or fed directly to the model.
    """

    def __init__(self, config: NaviDriveConfig):
        self._config = config

    def get_unique_name(self) -> str:
        """Inherited, see superclass."""
        suffix = sd_map_cache_suffix(self._config.sd_map_dir, int(self._config.sd_map_num_points), self._sd_map_pc_range())
        return f"transfuser_feature_{suffix}"

    def _sd_map_pc_range(self) -> Tuple[float, float, float, float]:
        pc_range = self._config.pc_range
        return (float(pc_range[0]), float(pc_range[1]), float(pc_range[3]), float(pc_range[4]))

    def _extract_status_features(self, agent_input: AgentInput, features: Dict[str, torch.Tensor]) -> None:
        """Extract ego status features (velocity, acceleration) and local ego poses into features dict."""
        status_features = []
        ego_poses = []
        for frame_id in range(4 - self._config.num_input_frames, 4, 1):
            parts = []
            velocity = torch.tensor(
                agent_input.ego_statuses[frame_id].ego_velocity, dtype=torch.float32)
            acceleration = torch.tensor(
                agent_input.ego_statuses[frame_id].ego_acceleration, dtype=torch.float32)
            parts += [velocity, acceleration]
            status_feature = torch.concatenate(parts)
            status_features.append(status_feature)
            ego_poses.append(torch.tensor(agent_input.ego_statuses[frame_id].ego_pose, dtype=torch.float32))
        features["status_feature"] = torch.stack(status_features, dim=0)
        features["ego_poses"] = torch.stack(ego_poses, dim=0)

    def compute_features(self, agent_input: AgentInput) -> Dict[str, torch.Tensor]:
        """Inherited, see superclass."""
        features = {}

        features['img_path_list'], features['matrices'], features['distortions'] = self._get_camera_feature(agent_input)
        features["lidar_feature"] = self._get_lidar_feature_SECOND(agent_input)
        self._extract_status_features(agent_input, features)
        self._add_sd_map_features(agent_input, features)

        return features

    def _add_sd_map_features(self, agent_input: AgentInput, features: Dict[str, torch.Tensor]) -> None:
        frame_indices = range(4 - self._config.num_input_frames, 4, 1)
        sd_map_frames = build_sd_map_frames(
            city=agent_input.city,
            global_ego_poses=agent_input.global_ego_poses,
            frame_indices=frame_indices,
            asset_dir=self._config.sd_map_dir,
            num_points=int(self._config.sd_map_num_points),
            pc_range=self._sd_map_pc_range(),
        )
        features["sd_map"] = [
            {
                "polylines": torch.from_numpy(frame["polylines"]),
                "categories": torch.from_numpy(frame["categories"]),
                "seg_keys": torch.from_numpy(frame["seg_keys"]),
            }
            for frame in sd_map_frames
        ]

    def _get_camera_feature(self, agent_input: AgentInput):
        """Extract camera image paths, calibration matrices, and distortion per frame."""
        raw_img_path_lists = []   # List[T] of List[N_cam] image paths
        matrices = []              # List[T] of {intrinsic, sensor2lidar_rot, sensor2lidar_trans}
        distortions = []           # List[T] of List[N_cam] distortion coefficients

        for frame_id in range(4 - self._config.num_input_frames, 4, 1):
            cameras = agent_input.cameras[frame_id]
            cam_list = select_cam_list(cameras, self._config.num_cams)
            raw_img_path_list = []
            distortion = []
            intrinsic = []
            sensor2lidar_rot = []
            sensor2lidar_trans = []

            for cam in cam_list:
                raw_img_path_list.append(cam.image)
                distortion.append(cam.distortion)
                intrinsic.append(cam.intrinsics)
                sensor2lidar_rot.append(cam.sensor2lidar_rotation[:3, :3])
                sensor2lidar_trans.append(cam.sensor2lidar_translation[:3])

            raw_img_path_lists.append(raw_img_path_list)
            distortions.append(distortion)
            matrices.append({
                'intrinsic': np.stack(intrinsic),
                'sensor2lidar_rot': np.stack(sensor2lidar_rot),
                'sensor2lidar_trans': np.stack(sensor2lidar_trans),
            })

        return raw_img_path_lists, matrices, distortions
    

    def _get_lidar_feature_SECOND(self, agent_input: AgentInput):
        """Extract lidar point cloud paths across temporal frames."""
        feature_list = []
        for frame_id in range(4 - self._config.num_input_frames, 4, 1):
            feature_list.append(agent_input.lidars[frame_id].lidar_path)
        return feature_list



# ===========================================================================
# NaviDriveTargetBuilder
# ===========================================================================

class NaviDriveTargetBuilder(AbstractTargetBuilder):
    """Output target builder for NaviDrive.

    Converts scene annotations (3D boxes, map, occupancy) into training
    target tensors stored in the dataset cache.
    """

    # nuPlan detection class names (order matters — index is used as label id)
    CLASSES = ('vehicle', 'pedestrian', 'bicycle', 'traffic_cone', 'czone_sign', 'barrier', 'generic_object')

    def __init__(self, config: NaviDriveConfig):
        self._config = config
        self.classes = self.CLASSES

    def get_unique_name(self) -> str:
        """Inherited, see superclass."""
        return "transfuser_target"

    def _compute_future_and_extras(
        self,
        scene: Scene,
        frame_idx: int,
        trajectory: torch.Tensor,
        agent_states: torch.Tensor,
        agent_labels: torch.Tensor,
        agent_tokens: List[str],
        target_dict: Dict[str, torch.Tensor],
    ) -> None:
        """Compute future agent motion, acceleration, and occupancy targets."""
        all_agent_traj = []
        all_agent_motion_masks = []
        future_start_idx = frame_idx + 1

        for future_idx in range(trajectory.shape[0]):
            frame_offset = trajectory[future_idx]
            future_frame = scene.frames[future_start_idx + future_idx]
            future_annos = future_frame.annotations

            future_boxes = self._transform_boxes_to_current_ego_frame(torch.tensor(future_annos.boxes), frame_offset)
            future_anno = copy.deepcopy(future_annos)
            future_anno.boxes = future_boxes
            future_agent_states, _, future_agent_tokens, = self._compute_agent_targets(future_anno)

            future_agent_states, future_agent_tokens, future_agent_masks = self._align_future_agent_states(
                future_agent_states, future_agent_tokens, agent_tokens
            )

            all_agent_traj.append(future_agent_states[:, :3])
            all_agent_motion_masks.append(future_agent_masks)

        all_agent_traj_stack = torch.stack(all_agent_traj, dim=0).transpose(0, 1)
        all_agent_traj_masks_stack = torch.stack(all_agent_motion_masks, dim=0).bool().transpose(0, 1)

        all_agent_traj_stack = torch.cat([agent_states[:, None, :3], all_agent_traj_stack], dim=1)
        # motion_mask[:, 0] holds the agent label, not a validity flag (cache format); every reader drops it ([..., 1:])
        all_agent_traj_masks_stack = torch.cat([agent_labels[:, None], all_agent_traj_masks_stack], dim=1)

        target_dict['motion_traj'] = all_agent_traj_stack
        target_dict['motion_mask'] = all_agent_traj_masks_stack

        det_next_acceleration, det_next_acceleration_mask = self._compute_det_next_acceleration_from_detection_annotations(
            scene=scene,
            frame_idx=frame_idx,
            trajectory=trajectory,
            current_agent_tokens=agent_tokens,
        )
        target_dict['agent_states'][det_next_acceleration_mask, -2:] = det_next_acceleration[det_next_acceleration_mask]
        target_dict['agent_states_3d'][det_next_acceleration_mask, -2:] = det_next_acceleration[det_next_acceleration_mask]
        target_dict['det_next_acceleration'] = det_next_acceleration
        target_dict['det_next_acceleration_mask'] = det_next_acceleration_mask

        target_dict['gt_occ_path'] = scene.frames[frame_idx].occ_gt_final_path

    def compute_targets(self, scene: Scene) -> Dict[str, torch.Tensor]:
        """Compute all training targets from a scene.

        Builds trajectory, 3D agent states, BEV semantic maps, future motion,
        occupancy and route targets (the route from config.route_index, see route_index.py).
        """
        trajectory = torch.tensor(
            scene.get_future_trajectory(num_trajectory_frames=self._config.trajectory_sampling.num_poses).poses
        )
        frame_idx = scene.scene_metadata.num_history_frames - 1
        annotations = scene.frames[frame_idx].annotations
        ego_pose = StateSE2(*scene.frames[frame_idx].ego_status.ego_pose)

        agent_states, agent_labels, agent_tokens, agent_states_3d = self._compute_agent_targets(annotations, return_3d_box=True)

        bev_semantic_map = self._compute_bev_semantic_map(annotations, scene.map_api, ego_pose)
        bev_semantic_map_multi_class = self._compute_bev_semantic_map_multi_class(annotations, scene.map_api, ego_pose, num_classes=7)
        target_dict = {
            "trajectory": trajectory,
            "agent_states": agent_states,
            "agent_states_3d": agent_states_3d,
            "agent_labels": agent_labels,
            "bev_semantic_map": bev_semantic_map,
            "bev_semantic_map_multi_class": bev_semantic_map_multi_class,
            "scene_frame_token": scene.frames[frame_idx].token,
            # int64 track-token ids aligned with agent_states ('' pad -> 0); pair-NC GT matching
            "agent_token_ids": torch.tensor([token_to_id(t) for t in agent_tokens], dtype=torch.long),
        }

        self._compute_future_and_extras(scene, frame_idx, trajectory, agent_states, agent_labels, agent_tokens, target_dict)
        target_dict.update(route_targets(self._config.route_index, scene.frames[frame_idx].token))

        return target_dict

    def _align_future_agent_states(self, source_agent: torch.Tensor, source_tokens: List[str], ref_tokens: List[str]) -> Tuple[torch.Tensor, List[str], torch.Tensor]:
        """
        Aligns the source agent states with the reference tokens.

        Assumes that every source token should be in ref_tokens.

        :param source_agent: (N, ...) source agent states
        :param source_tokens: List[str] of length N, source agent tokens
        :param ref_tokens: List[str] of length M, reference agent tokens (desired order)
        :return: 
            - aligned agent states (M, ...)
            - aligned tokens (List[str])
            - aligned labels (M,) as bool tensor indicating valid match
        """
        token_to_idx = {token: i for i, token in enumerate(source_tokens)}

        aligned_states = []
        aligned_tokens = []
        aligned_masks = []

        for token in ref_tokens:
            if token in token_to_idx and token != "":  # Allow empty token for padding
                aligned_states.append(source_agent[token_to_idx[token]])
                aligned_tokens.append(token)
                aligned_masks.append(True)
            else:
                aligned_states.append(torch.zeros_like(source_agent[0]))
                aligned_tokens.append("")
                aligned_masks.append(False)

        return (
            torch.stack(aligned_states, dim=0),
            aligned_tokens,
            torch.tensor(aligned_masks, dtype=torch.bool)
        )

    def _transform_boxes_to_current_ego_frame(self, boxes: torch.Tensor, points_rel: torch.Tensor) -> torch.Tensor:
        """
        Transforms bounding boxes from future ego frame to current ego frame using torch.

        :param boxes: shape (N, 7), [x, y, z, length, width, height, heading], in future ego coordinates
        :param points_rel: shape (3,), [dx, dy, dtheta], future ego pose relative to current ego
        :return: shape (N, 7), bounding boxes in current ego coordinates
        """
        dx, dy, dtheta = points_rel
        cos_theta = torch.cos(dtheta)
        sin_theta = torch.sin(dtheta)
        rotation_matrix = torch.stack([
            torch.stack([cos_theta, -sin_theta]),
            torch.stack([sin_theta,  cos_theta])
        ])  # shape (2, 2)
        boxes = boxes.to(rotation_matrix.dtype)  # SimScale logs store an empty gt_boxes as float32 (0, 7)

        x_future = boxes[:, BoundingBoxIndex._X]
        y_future = boxes[:, BoundingBoxIndex._Y]
        heading_future = boxes[:, BoundingBoxIndex._HEADING]

        coords_future = torch.stack([x_future, y_future], dim=-1)  # (N, 2)

        coords_current = coords_future @ rotation_matrix.T + torch.tensor([dx, dy], device=boxes.device)

        heading_current = heading_future + dtheta

        boxes_transformed = boxes.clone()
        boxes_transformed[:, BoundingBoxIndex._X] = coords_current[:, 0]
        boxes_transformed[:, BoundingBoxIndex._Y] = coords_current[:, 1]
        boxes_transformed[:, BoundingBoxIndex._HEADING] = heading_current

        return boxes_transformed

    def _transform_velocity_to_current_ego_frame(self, velocities: torch.Tensor, points_rel: torch.Tensor) -> torch.Tensor:
        """Rotate future-frame velocity vectors into current ego frame."""
        vel_xy = velocities[..., :2].to(dtype=torch.float64)
        dtheta = points_rel[2].to(device=vel_xy.device, dtype=vel_xy.dtype)
        cos_theta = torch.cos(dtheta)
        sin_theta = torch.sin(dtheta)
        rotation_matrix = torch.stack([
            torch.stack([cos_theta, -sin_theta]),
            torch.stack([sin_theta,  cos_theta])
        ]).to(device=vel_xy.device, dtype=vel_xy.dtype)

        vel_current = vel_xy @ rotation_matrix.T
        return vel_current
    
    def _compute_det_next_acceleration_from_detection_annotations(
        self,
        scene: Scene,
        frame_idx: int,
        trajectory: torch.Tensor,
        current_agent_tokens: List[str],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute acceleration from current/next detection annotation velocities.

        Note: next-frame velocity ordering/filtering is aligned to the same
        token-selection rule used by `_compute_agent_targets`.
        """
        max_agents = self._config.num_bounding_boxes
        device = trajectory.device

        det_next_acceleration = torch.zeros((max_agents, 2), dtype=torch.float32, device=device)
        det_next_acceleration_mask = torch.zeros((max_agents,), dtype=torch.bool, device=device)

        dt = float(self._config.trajectory_sampling.interval_length)

        class_names = self._config.det_class_names
        def _xy_in_lidar(x: float, y: float) -> bool:
            return (self._config.lidar_min_x <= x <= self._config.lidar_max_x) and (self._config.lidar_min_y <= y <= self._config.lidar_max_y)

        # current frame velocity map (already in current ego frame)
        cur_ann = scene.frames[frame_idx].annotations
        cur_vel_map: Dict[str, torch.Tensor] = {}
        for box, name, token, vel in zip(cur_ann.boxes, cur_ann.names, cur_ann.track_tokens, cur_ann.velocity_3d):
            if name in class_names and _xy_in_lidar(float(box[BoundingBoxIndex.X]), float(box[BoundingBoxIndex.Y])):
                cur_vel_map[token] = torch.tensor([vel[0], vel[1]], dtype=torch.float32, device=device)

        # next frame velocity map transformed to current ego frame
        nxt_ann = scene.frames[frame_idx + 1].annotations
        frame_offset = trajectory[0]
        next_boxes = self._transform_boxes_to_current_ego_frame(torch.tensor(nxt_ann.boxes), frame_offset)
        next_vels = self._transform_velocity_to_current_ego_frame(torch.tensor(nxt_ann.velocity_3d), frame_offset)

        nxt_vel_map: Dict[str, torch.Tensor] = {}
        for box, name, token, vel in zip(next_boxes, nxt_ann.names, nxt_ann.track_tokens, next_vels):
            if name in class_names and _xy_in_lidar(float(box[BoundingBoxIndex.X]), float(box[BoundingBoxIndex.Y])):
                nxt_vel_map[token] = vel.to(device=device, dtype=torch.float32)

        # keep the same selection/sorting policy as `_compute_agent_targets`
        # by reusing token ordering from that function on transformed next frame.
        future_anno = copy.deepcopy(nxt_ann)
        future_anno.boxes = next_boxes
        future_anno.velocity_3d = next_vels.detach().cpu().numpy()
        _, _, next_selected_tokens = self._compute_agent_targets(future_anno)

        next_selected_vel = torch.zeros((max_agents, 2), dtype=torch.float32, device=device)
        for i, token in enumerate(next_selected_tokens):
            if token != "" and token in nxt_vel_map:
                next_selected_vel[i] = nxt_vel_map[token]

        # align next velocity to current selected token order
        next_vel_aligned, _, next_valid_mask = self._align_future_agent_states(
            source_agent=next_selected_vel,
            source_tokens=next_selected_tokens,
            ref_tokens=current_agent_tokens,
        )
        next_vel_aligned = next_vel_aligned.to(device=device, dtype=torch.float32)
        next_valid_mask = next_valid_mask.to(device=device).bool()

        for i, token in enumerate(current_agent_tokens):
            if token == "":
                continue
            cur_valid = token in cur_vel_map
            if cur_valid and next_valid_mask[i]:
                det_next_acceleration[i] = (next_vel_aligned[i] - cur_vel_map[token]) / dt
                det_next_acceleration_mask[i] = True

        return det_next_acceleration, det_next_acceleration_mask

    def _compute_agent_targets(self, annotations: Annotations, return_3d_box=False) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Extracts 2D agent bounding boxes in ego coordinates
        :param annotations: annotation dataclass
        :return: tuple of bounding box values and labels (binary)
        """

        max_agents = self._config.num_bounding_boxes
        agent_states_list: List[npt.NDArray[np.float32]] = []
        agent_tokens_list: List[str] = []
        agent_boxes3d_list: List[npt.NDArray[np.float32]] = []
        agent_labels_list: List[npt.NDArray[np.int32]] = []

        def _xy_in_lidar(x: float, y: float, config: NaviDriveConfig) -> bool:
            return (config.lidar_min_x <= x <= config.lidar_max_x) and (config.lidar_min_y <= y <= config.lidar_max_y)

        for box, name, token, vel in zip(annotations.boxes, annotations.names, annotations.track_tokens, annotations.velocity_3d):
            box_x, box_y, box_heading, box_length, box_width = (
                box[BoundingBoxIndex.X],
                box[BoundingBoxIndex.Y],
                box[BoundingBoxIndex.HEADING],
                box[BoundingBoxIndex.LENGTH],
                box[BoundingBoxIndex.WIDTH],
            )

            if _xy_in_lidar(box_x, box_y, self._config):
                state = [box_x, box_y, box_heading, box_length, box_width]
                state.extend([vel[0], vel[1]])
                states_3d = np.concatenate([box, np.array([vel[0], vel[1]])]).astype(np.float32)  # (9,)

                state.extend([0.0, 0.0])  # filled later from det_next_acceleration
                states_3d = np.concatenate([states_3d, np.array([0.0, 0.0])]).astype(np.float32)

                agent_states_list.append(np.array(state, dtype=np.float32))
                agent_boxes3d_list.append(states_3d)

                agent_tokens_list.append(token)
                agent_labels_list.append(self.classes.index(name))

        agents_states_arr = np.array(agent_states_list)
        agents_labels_arr = np.array(agent_labels_list)

        # filter num_instances nearest
        agent_states = np.zeros((max_agents, BoundingBox2DIndex.size()+4), dtype=np.float32)
        agent_boxes3d = np.zeros((max_agents, 11), dtype=np.float32)

        # invalid/unknown acceleration slots are NaN so loss can mask exactly
        agent_states[:, -2:] = np.nan
        agent_boxes3d[:, -2:] = np.nan

        agent_labels = np.full(max_agents, -1, dtype=np.int32)
        selected_tokens = []

        if len(agents_states_arr) > 0:
            agents_states_arr = np.stack(agent_states_list, axis=0)     # (N, D)
            agents_boxes3d_arr = np.stack(agent_boxes3d_list, axis=0)   # (N, 11)

            distances = np.linalg.norm(agents_states_arr[..., BoundingBox2DIndex.POINT], axis=-1)
            argsort = np.argsort(distances)[:max_agents]

            # filter detections
            agents_states_arr = agents_states_arr[argsort]
            agents_boxes3d_arr = agents_boxes3d_arr[argsort]
            agent_states[: len(agents_states_arr)] = agents_states_arr
            agent_boxes3d[:len(agents_states_arr)] = agents_boxes3d_arr
            agent_labels[: len(agents_states_arr)] = agents_labels_arr[argsort]
            selected_tokens = [agent_tokens_list[i] for i in argsort]

        while len(selected_tokens) < max_agents:
            selected_tokens.append("")

        if return_3d_box:
            return torch.tensor(agent_states), torch.tensor(agent_labels), selected_tokens, torch.tensor(agent_boxes3d)
        else:
            return torch.tensor(agent_states), torch.tensor(agent_labels), selected_tokens,

    def _compute_bev_semantic_map(
        self, annotations: Annotations, map_api: AbstractMap, ego_pose: StateSE2
    ) -> torch.Tensor:
        """
        Creates sematic map in BEV
        :param annotations: annotation dataclass
        :param map_api: map interface of nuPlan
        :param ego_pose: ego pose in global frame
        :return: 2D torch tensor of semantic labels
        """

        bev_semantic_map = np.zeros(self._config.bev_semantic_frame, dtype=np.int64)
        for label, (entity_type, layers) in self._config.bev_semantic_classes.items():
            if entity_type == "polygon":
                entity_mask = self._compute_map_polygon_mask(map_api, ego_pose, layers)
            elif entity_type == "linestring":
                entity_mask = self._compute_map_linestring_mask(map_api, ego_pose, layers)
            else:
                entity_mask = self._compute_box_mask(annotations, layers)
            bev_semantic_map[entity_mask] = label

        return torch.Tensor(bev_semantic_map)

    def _compute_map_polygon_mask(
        self, map_api: AbstractMap, ego_pose: StateSE2, layers: List[SemanticMapLayer]
    ) -> npt.NDArray[np.bool_]:
        """
        Compute binary mask given a map layer class
        :param map_api: map interface of nuPlan
        :param ego_pose: ego pose in global frame
        :param layers: map layers
        :return: binary mask as numpy array
        """

        map_object_dict = map_api.get_proximal_map_objects(
            point=ego_pose.point, radius=self._config.bev_radius, layers=layers
        )
        map_polygon_mask = np.zeros(self._config.bev_semantic_frame[::-1], dtype=np.uint8)
        for layer in layers:
            for map_object in map_object_dict[layer]:
                polygon: Polygon = self._geometry_local_coords(map_object.polygon, ego_pose)
                exterior = np.array(polygon.exterior.coords).reshape((-1, 1, 2))
                exterior = self._coords_to_pixel(exterior)
                cv2.fillPoly(map_polygon_mask, [exterior], color=255)
        # OpenCV has origin on top-left corner
        map_polygon_mask = np.rot90(map_polygon_mask)[::-1]
        return map_polygon_mask > 0

    def _compute_map_linestring_mask(
        self, map_api: AbstractMap, ego_pose: StateSE2, layers: List[SemanticMapLayer]
    ) -> npt.NDArray[np.bool_]:
        """
        Compute binary of linestring given a map layer class
        :param map_api: map interface of nuPlan
        :param ego_pose: ego pose in global frame
        :param layers: map layers
        :return: binary mask as numpy array
        """
        map_object_dict = map_api.get_proximal_map_objects(
            point=ego_pose.point, radius=self._config.bev_radius, layers=layers
        )
        map_linestring_mask = np.zeros(self._config.bev_semantic_frame[::-1], dtype=np.uint8)
        for layer in layers:
            for map_object in map_object_dict[layer]:
                linestring: LineString = self._geometry_local_coords(map_object.baseline_path.linestring, ego_pose)
                points = np.array(linestring.coords).reshape((-1, 1, 2))
                points = self._coords_to_pixel(points)
                cv2.polylines(map_linestring_mask, [points], isClosed=False, color=255, thickness=2)
        # OpenCV has origin on top-left corner
        map_linestring_mask = np.rot90(map_linestring_mask)[::-1]
        return map_linestring_mask > 0

    def _compute_box_mask(self, annotations: Annotations, layers: TrackedObjectType) -> npt.NDArray[np.bool_]:
        """
        Compute binary of bounding boxes in BEV space
        :param annotations: annotation dataclass
        :param layers: bounding box labels to include
        :return: binary mask as numpy array
        """
        box_polygon_mask = np.zeros(self._config.bev_semantic_frame[::-1], dtype=np.uint8)
        for name_value, box_value in zip(annotations.names, annotations.boxes):
            agent_type = tracked_object_types[name_value]
            if agent_type in layers:
                # box_value = (x, y, z, length, width, height, yaw)
                x, y, heading = box_value[0], box_value[1], box_value[-1]
                box_length, box_width, box_height = box_value[3], box_value[4], box_value[5]
                agent_box = OrientedBox(StateSE2(x, y, heading), box_length, box_width, box_height)
                exterior = np.array(agent_box.geometry.exterior.coords).reshape((-1, 1, 2))
                exterior = self._coords_to_pixel(exterior)
                cv2.fillPoly(box_polygon_mask, [exterior], color=255)
        # OpenCV has origin on top-left corner
        box_polygon_mask = np.rot90(box_polygon_mask)[::-1]
        return box_polygon_mask > 0

    @staticmethod
    def _geometry_local_coords(geometry: Any, origin: StateSE2) -> Any:
        """
        Transform shapely geometry in local coordinates of origin.
        :param geometry: shapely geometry
        :param origin: pose dataclass
        :return: shapely geometry
        """

        a = np.cos(origin.heading)
        b = np.sin(origin.heading)
        d = -np.sin(origin.heading)
        e = np.cos(origin.heading)
        xoff = -origin.x
        yoff = -origin.y

        translated_geometry = affinity.affine_transform(geometry, [1, 0, 0, 1, xoff, yoff])
        rotated_geometry = affinity.affine_transform(translated_geometry, [a, b, d, e, 0, 0])

        return rotated_geometry

    def _coords_to_pixel(self, coords):
        """Transform ego-local coordinates to pixel indices of BEV map.

        :param coords: (N, 1, 2) array of (x, y) in ego-local frame
        :return: (N, 1, 2) array of (col, row) pixel indices
        """
        pixel_center = np.array([[
            (0 - self._config.preprocess_lidar_min_x) / self._config.bev_pixel_size,
            self._config.bev_pixel_width / 2.0,
        ]])
        coords_idcs = (coords / self._config.bev_pixel_size) + pixel_center
        return coords_idcs.astype(np.int32)

    def _compute_bev_semantic_map_multi_class(
        self,
        annotations: Annotations,
        map_api: AbstractMap,
        ego_pose: StateSE2,
        num_classes: int = 7,            # 0..6
    ) -> torch.Tensor:
        """Per-class binary BEV mask.

        Channel order: [0:bg, 1:road, 2:walkways, 3:centerline, 4:static_obj, 5:vehicle, 6:ped]
        Multi-hot (overlapping pixels set in both channels), bg = ~union(others).
        Returns: (num_classes, H, W) bool
        """
        H, W = self._config.bev_semantic_frame

        cls_masks = {c: np.zeros((H, W), dtype=np.bool_) for c in range(1, num_classes)}

        for label, (entity_type, layers) in self._config.bev_semantic_classes.items():
            if entity_type == "polygon":
                mask = self._compute_map_polygon_mask(map_api, ego_pose, layers)
            elif entity_type == "linestring":
                mask = self._compute_map_linestring_mask(map_api, ego_pose, layers)
            else:
                mask = self._compute_box_mask(annotations, layers)
            cls_masks[label] |= mask

        others_union = np.zeros((H, W), dtype=np.bool_)
        for c in range(1, num_classes):
            others_union |= cls_masks.get(c, np.zeros((H, W), dtype=np.bool_))
        bg_mask = ~others_union

        out = np.zeros((num_classes, H, W), dtype=np.bool_)
        out[0] = bg_mask
        for c in range(1, num_classes):
            out[c] = cls_masks.get(c, np.zeros((H, W), dtype=np.bool_))

        return torch.from_numpy(out)


class BoundingBox2DIndex(IntEnum):
    """Intenum for bounding boxes in NaviDrive."""

    _X = 0
    _Y = 1
    _HEADING = 2
    _LENGTH = 3
    _WIDTH = 4

    @classmethod
    def size(cls):
        valid_attributes = [
            attribute
            for attribute in dir(cls)
            if attribute.startswith("_") and not attribute.startswith("__") and not callable(getattr(cls, attribute))
        ]
        return len(valid_attributes)

    @classproperty
    def POINT(cls):
        # assumes X, Y have subsequent indices
        return slice(cls._X, cls._Y + 1)
