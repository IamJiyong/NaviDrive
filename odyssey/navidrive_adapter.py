"""Odyssey planner adapter for NaviDrive (referenced by navidrive.yaml).

Inputs, as in training:
  cameras    CAM_L0 / CAM_F0 / CAM_R0 at -1.0 / -0.5 / 0.0 s as JPEG paths (CAMERA_FILES); NaviDrive's
             LoadMultiViewImageFromFiles reads, undistorts and resizes them itself.
  SD map     the released OSM SD map (agent config sd_map_dir: osm_raw_<city>.json); the city comes from the Odyssey
             route sidecar, because closed-loop frames carry no map location.
  route      targets route_centerline (1, P, 5) / route_centerline_mask (1, P): the Odyssey route from the sidecar in
             the format of the training route targets (1 m points, ego frame).
  route flag each SD-map point's route_flag marks whether its SD segment lies on the route: the route's segments are
             found once per scene on the SD map (within 1 m of the route, heading within 45 deg, >= 3 m inside the
             route's 1 m buffer) and joined per step with the segments near this step's route points.
  status     velocity + acceleration (no driving command).

Selection is the model's own: Safety Guardrail filter + imitation argmax, generalist expert when the IntentGuide
confidence is below tau (agent config defaults). Runs are deterministic: seed 0, deterministic CUDA algorithms,
deterministic cuDNN, fixed cuBLAS workspace. The checkpoint ({"state_dict": {"agent.<param>": tensor}}) loads strictly.
"""
import json
import os
from pathlib import Path
from typing import Dict, List

# read when the first cuBLAS handle is created, i.e. before any CUDA matmul of this process
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np  # noqa: E402

from odyssey_bridge import ipc_common as ipc  # noqa: E402
from odyssey_bridge.planners.base import NavsimPlanner  # noqa: E402

SEED = 0
ROUTE_SEG_TOL_M = 1.0      # an SD segment is on the route within 1 m of a route point (as the training route targets)
HEADING_TOL_DEG = 45.0     # segment direction vs the route's travel direction there
MIN_OVERLAP_M = 3.0        # segment length inside the route's 1 m buffer (junction stubs stay out)
MIN_COVERAGE = 0.98        # share of route points with an on-route SD segment below which the run stops
_PATCHED = False


def _yaw(quat) -> float:
    w, x, y, z = (float(v) for v in quat)
    return float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def _patch_inference() -> None:
    """Planner process only.
    1. Cameras stay paths: AgentInput.from_scene_dict_list takes just_img_path but does not forward it to
       Cameras.from_camera_dict, so its default is bound to True here.
    2. City None -> empty SD map: only `odyssey_runtime check`'s synthetic step has no city; a real step without one
       stops in _build_agent_input."""
    global _PATCHED
    if _PATCHED:
        return
    from navsim.common import dataclasses as _nsd
    from navsim.agents.navidrive import navidrive_features as _nf
    from navsim.agents.navidrive.sd_map_features import empty_sd_map

    _orig = _nsd.Cameras.from_camera_dict.__func__

    def _from_camera_dict(cls, sensor_blobs_path, camera_dict, sensor_names, just_img_path=True):
        return _orig(cls, sensor_blobs_path, camera_dict, sensor_names, just_img_path)

    _nsd.Cameras.from_camera_dict = classmethod(_from_camera_dict)
    _orig_sd = _nf.build_sd_map_frames

    def _build_sd_map_frames(city, global_ego_poses, frame_indices, asset_dir, num_points, pc_range):
        if city is None:
            return [empty_sd_map(num_points) for _ in frame_indices]
        return _orig_sd(city=city, global_ego_poses=global_ego_poses, frame_indices=frame_indices,
                        asset_dir=asset_dir, num_points=num_points, pc_range=pc_range)

    _nf.build_sd_map_frames = _build_sd_map_frames
    _PATCHED = True


def city_segments(sd_root, city: str):
    """Directed SD segments of one city in map coordinates: (keys, heading, geometries, STRtree), with the segment
    keys, one-way rules and projection of NaviDrive's SD-map features."""
    import pyproj
    from shapely import STRtree
    from shapely.geometry import LineString
    from navsim.agents.navidrive import sd_map_features as F

    els = json.load(open(os.path.join(str(sd_root), f"osm_raw_{city}.json")))["elements"]
    ways = [e for e in els if e.get("type") == "way" and len(e.get("nodes", [])) >= 2
            and "sdv4_id" in e.get("tags", {})]
    if not ways:
        raise SystemExit(f"[navidrive] {sd_root}/osm_raw_{city}.json has no SD road ways (sdv4_id): not the "
                         f"released SD map")
    need = {n for w in ways for n in w["nodes"]}
    nodes = {e["id"]: (e["lon"], e["lat"]) for e in els if e.get("type") == "node" and e["id"] in need}
    ways = [w for w in ways if all(n in nodes for n in w["nodes"])]
    ids = list(nodes)
    tr = pyproj.Transformer.from_crs("EPSG:4326", f"EPSG:{F.CITY_EPSG[city]}", always_xy=True)
    x, y = tr.transform(np.array([nodes[i][0] for i in ids]), np.array([nodes[i][1] for i in ids]))
    xy = {i: (float(px), float(py)) for i, px, py in zip(ids, x, y)}
    keys, a_xy, b_xy = [], [], []
    for w in ways:
        ow = F._oneway(w["tags"])
        for u, v in zip(w["nodes"][:-1], w["nodes"][1:]):
            if xy[u] == xy[v]:
                continue                      # the SD-map graph drops zero-length segments
            if ow >= 0:
                keys.append(F.sd_segment_key(u, v)); a_xy.append(xy[u]); b_xy.append(xy[v])
            if ow <= 0:
                keys.append(F.sd_segment_key(v, u)); a_xy.append(xy[v]); b_xy.append(xy[u])
    a_xy, b_xy = np.asarray(a_xy), np.asarray(b_xy)
    geoms = np.array([LineString([a, b]) for a, b in zip(a_xy, b_xy)], dtype=object)
    heading = np.arctan2(b_xy[:, 1] - a_xy[:, 1], b_xy[:, 0] - a_xy[:, 0])
    return np.asarray(keys, dtype=np.int64), heading, geoms, STRtree(geoms)


def route_segments(segs, route_xy: np.ndarray):
    """On-route SD segments of one sidecar route (map frame): (keys, geometries, share of route points covered)."""
    import shapely
    from shapely.geometry import LineString

    keys, heading, geoms, tree = segs
    d = np.gradient(route_xy, axis=0)
    rh = np.arctan2(d[:, 1], d[:, 0])
    pi, si = tree.query(shapely.points(route_xy), predicate="dwithin", distance=ROUTE_SEG_TOL_M)
    dh = np.abs((heading[si] - rh[pi] + np.pi) % (2 * np.pi) - np.pi)
    ok = dh < np.radians(HEADING_TOL_DEG)
    coverage = float(np.isin(np.arange(len(route_xy)), pi[ok]).mean())
    cand = np.unique(si[ok])
    buf = LineString(route_xy).buffer(ROUTE_SEG_TOL_M)
    lengths = shapely.length(geoms[cand])
    overlap = shapely.length(shapely.intersection(geoms[cand], buf))
    sel = cand[overlap >= np.minimum(MIN_OVERLAP_M, 0.5 * lengths)]
    return keys[sel], geoms[sel], coverage


class NaviDrivePlanner(NavsimPlanner):
    TAG = "navidrive"
    CAMERA_FILES = True

    def build(self) -> None:
        import random

        import torch

        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True, warn_only=True)
        super().build()
        cfg = self.agent._config
        if self.navigation.get("sd_route") != "targets":
            raise SystemExit(f"[{self.TAG}] navigation.sd_route must be 'targets'")
        if not self._generic_route:
            raise SystemExit(f"[{self.TAG}] no route sidecar: no route, no city for the SD map")
        if os.environ.get("ODYSSEY_ROUTE_ORIGIN_XY"):
            raise SystemExit(f"[{self.TAG}] ODYSSEY_ROUTE_ORIGIN_XY is set: frame poses are not map coordinates, "
                             f"the SD map crop would be misplaced")
        root = Path(str(cfg.sd_map_dir))
        if not sorted(root.glob("osm_raw_*.json")):
            raise SystemExit(f"[{self.TAG}] sd_map_dir {root} holds no osm_raw_<city>.json (set OPENSCENE_DATA_ROOT; "
                             f"the SD map is in annotations/sd_map of the data release)")
        if int(cfg.route_num_points) != self._route_builder._num_points:
            raise SystemExit(f"[{self.TAG}] route_num_points {cfg.route_num_points} != sidecar route points "
                             f"{self._route_builder._num_points}")
        _patch_inference()
        from navsim.agents.navidrive.preprocess import LoadMultiViewImageFromFiles
        self._load_images = LoadMultiViewImageFromFiles
        self._sd_root = root
        self._city_segs, self._route_path, self._route_segs = {}, None, None
        self._sd_scene = self._flag_scene = None
        print(f"[{self.TAG}] selection: nc={cfg.guardrail_nc_threshold} pwnc={cfg.guardrail_pwnc_threshold} "
              f"dac={cfg.guardrail_dac_threshold} twdac={cfg.guardrail_twdac_threshold} "
              f"confidence_tau={cfg.intent_expert_confidence_threshold}", flush=True)
        random.seed(SEED)
        np.random.seed(SEED)
        torch.manual_seed(SEED)
        torch.cuda.manual_seed_all(SEED)

    def _build_agent(self) -> None:
        import torch
        from hydra import compose, initialize_config_dir
        from hydra.utils import instantiate

        agent_cfg_dir = os.path.join(self.repo, "navsim/planning/script/config/common/agent")
        with initialize_config_dir(version_base=None, config_dir=agent_cfg_dir):
            cfg = compose(config_name=self.cfg_name, overrides=self.overrides)
        self.agent = instantiate(cfg)
        self.agent._ensure_model()
        # mmap: many planner processes per node share the file pages
        state = torch.load(self.ckpt_path, map_location="cpu", weights_only=False, mmap=True)["state_dict"]
        bad = [k for k in state if not k.startswith("agent.")]
        if bad:
            raise SystemExit(f"[{self.TAG}] checkpoint keys outside agent.*: {bad[:5]}")
        self.agent.load_state_dict({k[len("agent."):]: v for k, v in state.items()}, strict=True)
        print(f"[{self.TAG}] checkpoint loaded strictly: {len(state)} tensors", flush=True)

    @property
    def uses_driving_command(self) -> bool:
        return False

    def _build_agent_input(self, scene_list: List[dict]):
        from navsim.common.dataclasses import AgentInput

        ipc.patch_lidar_for_camera_only()
        agent_input = AgentInput.from_scene_dict_list(
            scene_list, self.sensor_blobs_root, num_history_frames=ipc.NUM_HISTORY_FRAMES,
            sensor_config=self._sensor_config, just_img_path=True)
        if scene_list[-1].get("scene_token") == "odyssey_probe":
            agent_input.city = None           # check's synthetic step: empty SD map
            return agent_input
        city = self._route_builder.map_location(scene_list[-1])
        if not city:
            raise SystemExit(f"[{self.TAG}] route sidecar has no map_location for "
                             f"{scene_list[-1].get('scene_token', '?')}; refusing to plan without the SD map")
        agent_input.city = city
        return agent_input

    def _build_features(self, agent_input, scene_list: List[dict]) -> Dict:
        features = super()._build_features(agent_input, scene_list)      # sets self._newest_frame
        features, _ = self._load_images(self.agent._config, features, None)
        features.pop("matrices", None)          # the model reads the camera calibration from other keys
        features.pop("lidar_feature", None)     # camera-only model
        frames = features["sd_map"]
        scene = scene_list[-1].get("scene_token")
        if scene != self._sd_scene:
            self._sd_scene = scene
            counts = [int(f["polylines"].shape[0]) for f in frames]
            print(f"[{self.TAG}] scene={scene} city={agent_input.city} sd_map polylines per frame={counts}"
                  + ("  WARNING: empty SD map" if not any(counts) else ""), flush=True)
        # the model reads each SD frame per sample (frame["polylines"][i]) as the training collate delivers it
        features["sd_map"] = [{k: [v.to(self.device)] for k, v in f.items()} for f in frames]
        return features

    def _batch(self, value):
        import torch

        if torch.is_tensor(value):
            return value.unsqueeze(0).to(self.device)
        return value

    def _route_keys(self, city: str, route, mask):
        """SD segment keys on the route near this step's route points (map frame)."""
        import shapely
        import torch

        path = self._route_builder._sel_path
        if path != self._route_path:
            if city not in self._city_segs:
                self._city_segs[city] = city_segments(self._sd_root, city)
            with np.load(path, allow_pickle=False) as z:
                route_xy = np.asarray(z["route_xy"], float)
            keys, geoms, cov = route_segments(self._city_segs[city], route_xy)
            print(f"[{self.TAG}] route {os.path.basename(os.path.dirname(path)) or path}: {len(keys)} on-route SD "
                  f"segments, route points covered {cov:.3f}", flush=True)
            if cov < MIN_COVERAGE or not len(keys):
                raise SystemExit(f"[{self.TAG}] {path}: only {cov:.3f} of the route lies on SD segments "
                                 f"({len(keys)} segments); refusing to plan with a broken route flag")
            self._route_path, self._route_segs = path, (keys, geoms)
        keys, geoms = self._route_segs
        f = self._newest_frame
        ox, oy = (float(v) for v in np.asarray(f["ego2global_translation"], float)[:2])
        oh = _yaw(f["ego2global_rotation"])
        m = mask[0].detach().cpu().numpy().astype(bool)
        loc = route[0].detach().cpu().numpy()[m][:, :2].astype(float)
        if not len(loc):
            return torch.zeros(0, dtype=torch.int64)
        c, s = np.cos(oh), np.sin(oh)
        glob = np.stack([ox + c * loc[:, 0] - s * loc[:, 1], oy + s * loc[:, 0] + c * loc[:, 1]], axis=1)
        near = shapely.distance(geoms, shapely.multipoints(glob)) < ROUTE_SEG_TOL_M
        return torch.tensor(sorted(set(keys[near].tolist())), dtype=torch.int64)

    def _forward(self, features: Dict) -> Dict:
        import torch

        route, mask = self._route_builder.build(self._newest_frame)
        targets = {"route_centerline": route.to(self.device), "route_centerline_mask": mask.to(self.device)}
        probe = self._newest_frame.get("scene_token") == "odyssey_probe"
        city = None if probe else self._route_builder.map_location(self._newest_frame)
        if city:
            keys = self._route_keys(city, route, mask).to(self.device)
        else:
            keys = torch.zeros(0, dtype=torch.int64, device=self.device)
        on = []
        for fr in features["sd_map"]:
            seg = fr.pop("seg_keys")
            flags = [torch.isin(t, keys).float() for t in seg]
            fr["route_flag"] = flags
            on.append(int(sum(int(x.sum().item()) for x in flags)))
        scene = self._newest_frame.get("scene_token")
        if not probe:
            if keys.numel() == 0:
                raise SystemExit(f"[{self.TAG}] scene={scene}: no SD route segment on a real step (city={city}); "
                                 f"refusing to plan without the route flag")
            if scene != self._flag_scene:
                self._flag_scene = scene
                print(f"[{self.TAG}] scene={scene} city={city} route_keys={int(keys.numel())} "
                      f"on_route_points per frame={on}" + ("  WARNING: no SD point on route" if not any(on) else ""),
                      flush=True)
        return self.agent.forward(features, targets)
