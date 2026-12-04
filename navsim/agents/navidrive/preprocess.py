"""NaviDrive preprocessing pipeline.

Applied at training / evaluation time after loading cached features and targets.
Handles image loading from paths, calibration transforms, occupancy loading,
class filtering, and spatial range filtering.
"""

import os
import signal
from contextlib import contextmanager

import cv2
import numpy as np
import torch


# ---------------------------------------------------------------------------
# Occupancy loading globals
# ---------------------------------------------------------------------------

_OCC_LOAD_TIMEOUT_SEC = 5.0
_OCC_FAILURES = 0   # occupancy GT files that failed to load in this process (dataloader worker)


@contextmanager
def _occ_load_timeout(timeout_sec: float):
    """Best-effort wall timeout for OCC file access in dataloader workers."""
    if timeout_sec <= 0:
        yield
        return
    if not hasattr(signal, "SIGALRM"):
        yield
        return
    try:
        previous_handler = signal.getsignal(signal.SIGALRM)
    except Exception:
        yield
        return

    def _handler(_signum, _frame):
        raise TimeoutError("OCC load timed out")

    armed = False
    try:
        signal.signal(signal.SIGALRM, _handler)
        signal.setitimer(signal.ITIMER_REAL, float(timeout_sec))
        armed = True
    except Exception:
        yield
        return

    try:
        yield
    finally:
        if armed:
            try:
                signal.setitimer(signal.ITIMER_REAL, 0.0)
                signal.signal(signal.SIGALRM, previous_handler)
            except Exception:
                pass


def _warn_occ_failure(path: str, reason: str):
    """Count a failed occupancy GT load; warn at the 1st, 10th, 100th, ... failure of this worker."""
    global _OCC_FAILURES
    _OCC_FAILURES += 1
    if _OCC_FAILURES == 10 ** (len(str(_OCC_FAILURES)) - 1):
        print(f"[LoadOccupancy][WARN] pid {os.getpid()}: {_OCC_FAILURES} occupancy GT file(s) failed to load so far, "
              f"those samples get no occupancy GT (occ_valid_mask False); latest: {reason} {path}", flush=True)


def _resolve_occ_path(path: str) -> str:
    """Absolute paths are used as they are. The logs store relative paths dataset/openscene-v1.0/occupancy/...:
    OPENSCENE_DATA_ROOT takes the place of their leading 'dataset' directory (unset: ./dataset)."""
    if os.path.isabs(path):
        return path
    parts = path.split(os.sep)
    if parts[0] == "dataset":
        parts = parts[1:]
    return os.path.join(os.environ.get("OPENSCENE_DATA_ROOT", "dataset"), *parts)


# ---------------------------------------------------------------------------
# Calibration / projection utilities
# ---------------------------------------------------------------------------

def build_lidar2cam(rots: torch.Tensor, trans: torch.Tensor) -> torch.Tensor:
    """
    rots:  [N,3,3] sensor->lidar (cam->lidar)
    trans: [N,3]   sensor->lidar translation
    return: [N,4,4] lidar->cam
    """
    rots = rots.to(dtype=torch.float32)
    trans = trans.to(dtype=torch.float32)

    Rinv = torch.inverse(rots)                                  # [N,3,3]
    t    = (-Rinv @ trans.unsqueeze(-1)).squeeze(-1)            # [N,3]

    N = rots.shape[0]
    Rt = torch.eye(4, dtype=torch.float32, device=rots.device).unsqueeze(0).repeat(N, 1, 1)
    Rt[:, :3, :3] = Rinv
    Rt[:, :3,  3] = t
    return Rt


def fold_post_into_intrinsics(intrins: torch.Tensor,
                              post_rots: torch.Tensor,
                              post_trans: torch.Tensor) -> torch.Tensor:
    """
    intrins:   [N,3,3]
    post_rots: [N,3,3] (crop/resize scale applied)
    post_trans:[N,3]   (crop/resize translate applied)
    return:    [N,3,3]  K_eff
    """
    intrins = intrins.to(dtype=torch.float32)
    post_rots = post_rots.to(dtype=torch.float32)
    post_trans = post_trans.to(dtype=torch.float32)

    N = intrins.shape[0]
    A = torch.eye(3, dtype=torch.float32, device=intrins.device).unsqueeze(0).repeat(N, 1, 1)
    A[:, :2, :2] = post_rots[:, :2, :2]
    A[:, 0, 2]   = post_trans[:, 0]
    A[:, 1, 2]   = post_trans[:, 1]
    return A @ intrins


def _compute_post_transform(orig_hw, crop_offset_hw, resize_wh):
    """
    orig_hw: (H0, W0) of undistorted image
    crop_offset_hw: (top, left)  symmetric crop (top/bottom, left/right)
    resize_wh: (W_new, H_new)
    return:
      post_rot:  (3,3)
      post_tran: (3,)
    """
    H0, W0 = orig_hw
    top, left = crop_offset_hw
    W_new, H_new = resize_wh

    Hc = H0 - 2 * top
    Wc = W0 - 2 * left
    if Hc <= 0 or Wc <= 0:
        raise ValueError(f"Invalid crop. orig={(H0,W0)}, crop_offset={(top,left)}")

    sx = float(W_new) / float(Wc)
    sy = float(H_new) / float(Hc)

    post_rot = np.eye(3, dtype=np.float32)
    post_rot[0, 0] = sx
    post_rot[1, 1] = sy

    post_tran = np.zeros(3, dtype=np.float32)
    post_tran[0] = -sx * float(left)
    post_tran[1] = -sy * float(top)
    return post_rot, post_tran


def _build_lidar2img(K_eff: torch.Tensor, lidar2cam: torch.Tensor) -> torch.Tensor:
    """
    K_eff:    [N,3,3]
    lidar2cam:[N,4,4]
    return:   [N,4,4] with top3x4 = K_eff @ lidar2cam[:3,:4]
    """
    N = K_eff.shape[0]
    P = torch.zeros((N, 4, 4), dtype=torch.float32, device=K_eff.device)
    P[:, 3, 3] = 1.0
    P[:, :3, :4] = K_eff @ lidar2cam[:, :3, :4]
    return P

# ---------------------------------------------------------------------------
# Occupancy voxelization
# ---------------------------------------------------------------------------

def points_to_dense_voxel(
    points,
    labels,
    pc_range=(-0.0, -32.0, -4.0, 50.0, 32.0, 4.0),
    voxel_size=0.5,
    empty_value=0,
    dtype=np.int16
):
    """
    points: (N, 3) [x, y, z]
    labels: (N,)  class id
    pc_range: (x_min, y_min, z_min, x_max, y_max, z_max)
    Majority vote per voxel when several points fall in it (ties broken by smaller label).
    """

    x_min, y_min, z_min, x_max, y_max, z_max = pc_range
    mins = np.array([x_min, y_min, z_min], dtype=np.float32)
    maxs = np.array([x_max, y_max, z_max], dtype=np.float32)

    H = int((x_max - x_min) / voxel_size)
    W = int((y_max - y_min) / voxel_size)
    D = int((z_max - z_min) / voxel_size)

    grid = np.full((H, W, D), empty_value, dtype=dtype)

    points = np.asarray(points, dtype=np.float32)
    labels = np.asarray(labels, dtype=dtype)

    # points within range (max side exclusive)
    mask = np.all((points >= mins) & (points < maxs), axis=1)
    pts = points[mask]
    lbl = labels[mask]

    if pts.shape[0] == 0:
        return grid

    ijk = np.floor((pts - mins) / voxel_size).astype(np.int64)

    ijk[:, 0] = np.clip(ijk[:, 0], 0, H - 1)
    ijk[:, 1] = np.clip(ijk[:, 1], 0, W - 1)
    ijk[:, 2] = np.clip(ijk[:, 2], 0, D - 1)

    lin = ijk[:, 0] + ijk[:, 1] * H + ijk[:, 2] * H * W

    # run lengths of identical (voxel, label) pairs
    order = np.lexsort((lbl, lin))
    lin_s = lin[order]
    lbl_s = lbl[order]

    pair_change = np.r_[
        True,
        (lin_s[1:] != lin_s[:-1]) | (lbl_s[1:] != lbl_s[:-1])
    ]
    starts = np.flatnonzero(pair_change)
    counts = np.diff(np.r_[starts, len(lin_s)])

    uniq_lin = lin_s[starts]
    uniq_lbl = lbl_s[starts]

    # most frequent label per voxel (tie: smaller label)
    order2 = np.lexsort((uniq_lbl, -counts, uniq_lin))
    lin2 = uniq_lin[order2]
    lbl2 = uniq_lbl[order2]

    first = np.r_[True, lin2[1:] != lin2[:-1]]
    sel_lin = lin2[first]
    sel_lbl = lbl2[first]

    iz = sel_lin // (H * W)
    rem = sel_lin % (H * W)
    iy = rem // H
    ix = rem % H

    grid[ix, iy, iz] = sel_lbl
    return grid

def preprocess_occ(gt_occ, pc_range=[-50.0, -50.0, -4.0, 50.0, 50.0, 4.0]):
    """Convert sparse occupancy indices to a dense voxel grid (0.5 m voxels)."""
    voxel_size = 0.5

    # GT: (linear voxel index, class) pairs on a [200, 200, 16] grid over [-50, 50] x [-50, 50] x [-4, 4] m
    gt_x_min, gt_y_min, gt_z_min, gt_x_max, gt_y_max, gt_z_max = -50, -50, -4, 50, 50, 4

    occ_xdim = int((gt_x_max - gt_x_min) / voxel_size)
    occ_ydim = int((gt_y_max - gt_y_min) / voxel_size)
    occ_zdim = int((gt_z_max - gt_z_min) / voxel_size)

    occ_index, occ_cls = gt_occ[:, 0], gt_occ[:, 1]
    occ_cls += 1
    if len(occ_index) == 0:
        return np.zeros((0,3)), np.zeros(0)

    x = occ_index % occ_xdim
    y = (occ_index // occ_xdim) % occ_ydim
    z = occ_index // (occ_xdim*occ_ydim)
    points = np.stack([
        (x + 0.5) / occ_xdim * (gt_x_max - gt_x_min) + gt_x_min,
        (y + 0.5) / occ_ydim * (gt_y_max - gt_y_min) + gt_y_min,
        (z + 0.5) / occ_zdim * (gt_z_max - gt_z_min) + gt_z_min,
    ], axis=1)
    labels = occ_cls

    x_min, y_min, z_min, x_max, y_max, z_max = pc_range

    # re-voxelise onto pc_range; the GT ends at x = 50 m
    grid = points_to_dense_voxel(
        points, labels,
        pc_range=(x_min, y_min, z_min, min(x_max, gt_x_max), y_max, z_max),
        voxel_size=voxel_size, empty_value=0, dtype=np.int16,
    )

    return grid
# ===========================================================================
# Image loading & calibration
# ===========================================================================
def _resolve_cached_sensor_blob_path(path: str) -> str:
    if os.path.exists(path):
        return path

    for split in ("trainval", "test"):
        marker = f"/sensor_blobs/{split}/"
        if marker not in path:
            continue
        rel_path = path.split(marker, 1)[1]
        candidates = [
            os.path.join("dataset", "sensor_blobs", split, rel_path),
            os.path.join(os.environ.get("OPENSCENE_DATA_ROOT", "dataset"), "sensor_blobs", split, rel_path),
        ]
        for candidate in candidates:
            if os.path.exists(candidate):
                return candidate
    return path


def LoadMultiViewImageFromFiles(config, features, targets=None):
    """
    Inputs (assumes CacheOnlyDataset):
      - features['img_path_list']: List[T] of List[N] (frame t, cam c image path)
      - features['matrices']      : List[T] of dict OR dict
            dict keys:
              'intrinsic'         : (N,3,3)
              'sensor2lidar_rot'  : (N,3,3)  cam->lidar
              'sensor2lidar_trans': (N,3)    cam->lidar
      - features['distortions']   : List[T] of List[N]

    Outputs (added to features):
      - camera_feature: (T,N,3,H,W) uint8 (the model divides by 255 on GPU)
      - extrinsics    : (T,N,4,4)  lidar->cam
      - intrinsics    : (T,N,3,3)  K_eff (crop/resize applied)
      - lidar2img     : (T,N,4,4)
    """
    img_paths_T = features.pop("img_path_list", None)
    mats_T = features.pop("matrices", None)
    dist_T = features.pop("distortions", None)

    if img_paths_T is None or mats_T is None or dist_T is None:
        raise KeyError("features must contain 'img_path_list', 'matrices', 'distortions'")

    T = len(img_paths_T)
    assert len(mats_T) == T, f"matrices must be List[T], got len={len(mats_T)} vs T={T}"

    resize_wh = tuple(config.resize_shape)
    crop_offset = tuple(config.crop_offset)

    camera_T = []
    extr_T = []
    intr_T = []
    lidar2img_T = []
    matrices_T = []  # List[T] of [rots, trans, K, post_rots, post_trans, bda]

    for t in range(T):
        paths = img_paths_T[t]
        N = len(paths)
        mats = mats_T[t]
        dists = dist_T[t]

        imgs_N = []
        Ks = []
        post_rots = []
        post_trans = []
        rots = []
        trans = []

        for c in range(N):
            path = os.fspath(paths[c])

            path = _resolve_cached_sensor_blob_path(path)

            img_bgr = cv2.imread(path, cv2.IMREAD_COLOR)
            if img_bgr is None:
                raise FileNotFoundError(f"Failed to read image: {path}")
            H0, W0 = img_bgr.shape[:2]

            K = np.asarray(mats["intrinsic"][c], dtype=np.float32).reshape(3, 3)
            dist = np.asarray(dists[c], dtype=np.float32).reshape(-1)

            # undistort
            map1, map2 = cv2.initUndistortRectifyMap(
                K, dist, None, K, (W0, H0), cv2.CV_32FC1
            )
            undist_bgr = cv2.remap(img_bgr, map1, map2, interpolation=cv2.INTER_LINEAR)
            undist_rgb = cv2.cvtColor(undist_bgr, cv2.COLOR_BGR2RGB)

            # symmetric crop + resize
            top, left = int(crop_offset[0]), int(crop_offset[1])
            if top == 0 and left == 0:
                cropped = undist_rgb
            else:
                cropped = undist_rgb[top:H0 - top, left:W0 - left]

            resized = cv2.resize(cropped, resize_wh, interpolation=cv2.INTER_LINEAR)

            # crop + resize as a post transform, folded into the intrinsics
            post_rot, post_tran = _compute_post_transform(
                orig_hw=(H0, W0),
                crop_offset_hw=(top, left),
                resize_wh=resize_wh,
            )

            img_t = torch.from_numpy(resized).permute(2, 0, 1).contiguous()
            imgs_N.append(img_t)

            Ks.append(torch.from_numpy(K))
            post_rots.append(torch.from_numpy(post_rot))
            post_trans.append(torch.from_numpy(post_tran))
            rots.append(torch.as_tensor(mats["sensor2lidar_rot"][c], dtype=torch.float32))
            trans.append(torch.as_tensor(mats["sensor2lidar_trans"][c], dtype=torch.float32))

        camera_T.append(torch.stack(imgs_N, dim=0))  # (N,3,H,W)

        Ks_t = torch.stack(Ks, dim=0)                # (N,3,3)
        post_rots_t = torch.stack(post_rots, dim=0)  # (N,3,3)
        post_trans_t = torch.stack(post_trans, dim=0) # (N,3)
        rots_t = torch.stack(rots, dim=0)             # (N,3,3)
        trans_t = torch.stack(trans, dim=0)            # (N,3)

        lidar2cam_t = build_lidar2cam(rots_t, trans_t)                        # (N,4,4)
        K_eff_t = fold_post_into_intrinsics(Ks_t, post_rots_t, post_trans_t)  # (N,3,3)
        lidar2img_t = _build_lidar2img(K_eff_t, lidar2cam_t)                  # (N,4,4)
        matrices_T.append([
            rots_t,                                                  # (N,3,3) cam->lidar rot
            trans_t,                                                 # (N,3)   cam->lidar trans
            Ks_t,                                                    # (N,3,3) original K (unfolded)
            post_rots_t,                                             # (N,3,3) image-aug rot
            post_trans_t,                                            # (N,3)   image-aug trans
            torch.eye(3, dtype=torch.float32),                       # (3,3)   bda (identity)
        ])

        extr_T.append(lidar2cam_t)
        intr_T.append(K_eff_t)
        lidar2img_T.append(lidar2img_t)

    features["camera_feature"] = torch.stack(camera_T, dim=0)    # (T,N,3,H,W)
    features["extrinsics"]     = torch.stack(extr_T, dim=0)      # (T,N,4,4)
    features["intrinsics"]     = torch.stack(intr_T, dim=0)      # (T,N,3,3)
    features["lidar2img"]      = torch.stack(lidar2img_T, dim=0) # (T,N,4,4)
    features["matrices"]       = matrices_T                       # List[T] of 6-tuple

    return features, targets

def LoadOccupancy(config, targets):
    occ_h = config.occ_h
    occ_w = config.occ_w
    occ_d = config.occ_d

    def _set_invalid():
        targets['occ_gt'] = torch.zeros((occ_h, occ_w, occ_d), dtype=torch.int16)
        targets['occ_valid_mask'] = torch.tensor([False], dtype=torch.bool)

    gt_occ_path = targets.pop("gt_occ_path", None)
    if gt_occ_path is None:
        _set_invalid()
        return targets

    occ_path = _resolve_occ_path(gt_occ_path)
    try:
        with _occ_load_timeout(_OCC_LOAD_TIMEOUT_SEC):
            if not os.path.exists(occ_path):
                raise FileNotFoundError(occ_path)
            gt_occ = np.load(occ_path, allow_pickle=False)

        grid = preprocess_occ(
            gt_occ,
            config.pc_range,
        )
        # preprocess_occ may return an empty tuple for empty input; treat as valid-empty voxel grid.
        if not isinstance(grid, np.ndarray):
            grid = np.zeros((occ_h, occ_w, occ_d), dtype=np.int16)
        targets['occ_gt'] = torch.from_numpy(grid)  # (H,W,D) int16
        targets['occ_valid_mask'] = torch.tensor([True], dtype=torch.bool)
    except Exception as exc:
        _warn_occ_failure(occ_path, type(exc).__name__)
        _set_invalid()

    return targets


# ---------------------------------------------------------------------------
# Annotation filtering
# ---------------------------------------------------------------------------

def ObjectNameFilter(config, targets):
    """
    Keep only classes listed in config.det_class_names as valid.
    Remap label ids and invalidate (set to -1/zero) unlisted classes.

    Affected keys (processed only if present):
      - 3D: agent_labels, agent_states, agent_states_3d
      - Trajectory: motion_traj, motion_mask
    """
    CLASSES = (
        'vehicle', 'pedestrian', 'bicycle', 'traffic_cone',
        'czone_sign', 'barrier', 'generic_object'
    )

    det_names = list(config.det_class_names)

    original_ids = [CLASSES.index(n) for n in det_names]
    max_original_id = len(CLASSES)
    
    agent_keep = None
    if "agent_labels" in targets:
        lbl = targets["agent_labels"] # [N]

        lbl_long = lbl.long()
        device = lbl_long.device

        # map_tensor[old_id] = new_id (0..K-1), unlisted classes -> -1
        map_tensor = torch.full((max_original_id + 1,), -1, dtype=torch.long, device=device)
        for new_id, old_id in enumerate(original_ids):
            if old_id < map_tensor.size(0):
                map_tensor[old_id] = new_id
        
        safe_lbl = lbl_long.clone()
        invalid_mask = (safe_lbl < 0) | (safe_lbl >= max_original_id)
        safe_lbl[invalid_mask] = max_original_id  # dummy index -> maps to -1

        new_lbl = map_tensor[safe_lbl]

        agent_keep = (new_lbl != -1)
        
        targets["agent_labels"] = torch.where(
            agent_keep, new_lbl, torch.full_like(new_lbl, -1)
        )

        if "agent_states" in targets:
            st = targets["agent_states"]
            st2 = st.clone()
            st2[~agent_keep] = 0
            targets["agent_states"] = st2
        
        if "agent_states_3d" in targets:
            st3d = targets['agent_states_3d']
            st3d2 = st3d.clone()
            st3d2[~agent_keep] = 0
            targets['agent_states_3d'] = st3d2

        if "motion_mask" in targets:
            mm = targets["motion_mask"].clone().bool()
            mm[~agent_keep] = False
            targets["motion_mask"] = mm
        if "motion_traj" in targets:
            mt = targets["motion_traj"].clone()
            mt[~agent_keep] = 0
            targets["motion_traj"] = mt

    return targets


def ObjectRangeFilter(config, targets):
    """Filter agents outside spatial range and crop BEV maps to pc_range."""
    lidar_min_x = config.lidar_min_x
    lidar_max_x = config.lidar_max_x
    lidar_min_y = config.lidar_min_y
    lidar_max_y = config.lidar_max_y
    pc_range = config.pc_range
    bev_pixel_size = config.bev_pixel_size

    # agents: zero out those outside the lidar range, valid first
    if ("agent_states" in targets) and ("agent_labels" in targets):
        gt  = targets["agent_states"]
        lbl = targets["agent_labels"]

        x, y = gt[..., 0], gt[..., 1]
        in_range = (
            (x >= lidar_min_x) & (x <= lidar_max_x) &
            (y >= lidar_min_y) & (y <= lidar_max_y)
        )
        valid_mask = torch.logical_and(in_range, lbl != -1)

        perm = torch.argsort(valid_mask.to(torch.int8), descending=True)
        sorted_valid_mask = valid_mask[perm]
        sorted_gt = gt[perm]
        sorted_lbl = lbl[perm].masked_fill(~sorted_valid_mask, -1).long()
        sorted_gt[~sorted_valid_mask] = 0

        targets['agent_states'] = sorted_gt
        targets['agent_labels'] = sorted_lbl

        if "motion_traj" in targets:
            targets["motion_traj"] = targets["motion_traj"][perm]
        if "motion_mask" in targets:
            targets["motion_mask"] = targets["motion_mask"][perm].to(torch.bool)

        if ("motion_traj" in targets) and ("motion_mask" in targets):
            targets["motion_mask"] = targets['motion_mask'] & sorted_valid_mask.unsqueeze(-1)
            targets['motion_traj'][~sorted_valid_mask] = 0

        if "agent_states_3d" in targets:
            st3d = targets["agent_states_3d"]
            st3d2 = st3d[perm].clone()
            st3d2[~sorted_valid_mask] = 0
            targets["agent_states_3d"] = st3d2

    if 'bev_semantic_map' in targets:
        x_min, y_min, x_max, y_max = pc_range[0], pc_range[1], pc_range[3], pc_range[4]
        gt_bev_semantic_map = targets['bev_semantic_map']
        h, w = gt_bev_semantic_map.shape
        center_x, center_y = h // 2, w // 2

        gt_xmin = -x_min // bev_pixel_size
        gt_ymin = -y_min // bev_pixel_size
        gt_xmax = x_max // bev_pixel_size
        gt_ymax = y_max // bev_pixel_size

        targets['bev_semantic_map'] = gt_bev_semantic_map[int(center_x-gt_xmin):int(center_x+gt_xmax), int(center_y-gt_ymin):int(center_y+gt_ymax)]

        if 'bev_semantic_map_multi_class' in targets:
            gt_bev_multi = targets['bev_semantic_map_multi_class']
            targets['bev_semantic_map_multi_class'] = gt_bev_multi[:, int(center_x-gt_xmin):int(center_x+gt_xmax), int(center_y-gt_ymin):int(center_y+gt_ymax)]

    return targets


def LoadAnnotations(config, targets):
    """Reorder agent_states_3d fields and clean up unused target keys."""
    # Reorder: (x,y,z,l,w,h,yaw,...) -> (x,y,yaw,l,w,z,h,...)
    targets['agent_states_3d'] = targets['agent_states_3d'][..., [0, 1, 6, 3, 4, 2, 5, 7, 8, 9, 10]]
    _ = targets.pop('det_next_acceleration', None)
    _ = targets.pop('det_next_acceleration_mask', None)

    _ = targets.pop('vector_map', None)
    _ = targets.pop('vector_label', None)
    
    return targets
        


def preprocess(config, features, targets):
    """Runtime preprocessing pipeline applied after loading cached features/targets."""
    features, targets = LoadMultiViewImageFromFiles(config, features, targets)
    targets = LoadAnnotations(config, targets)
    targets = LoadOccupancy(config, targets)
    targets = ObjectNameFilter(config, targets)
    targets = ObjectRangeFilter(config, targets)

    # SD route flag: an SD-map point is on the route iff its raw OSM segment is one of the route's segments
    route_keys = targets.pop("route_sd_seg_keys")
    for frame in features["sd_map"]:
        frame["route_flag"] = torch.isin(frame.pop("seg_keys"), route_keys).float()

    return features, targets


