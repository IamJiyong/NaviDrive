"""Per-token static inputs of the GPU PDM scorer (gpu_scorer), baked once from the metric cache, one .npz per token:

  drivable / on-route / intersection polygons (packed), lane-id raster  -> area tests
  agent boxes at every observation step + per-track flags               -> collisions, TTC
  centreline (points + arc length)                                       -> progress
The drivable / on-route / intersection rasters and pdm_progress are stored too but not read.

CLI:  python -m navsim.agents.navidrive.safety_targets.static_blob \
          --cache $NAVSIM_EXP_ROOT/train_metric_cache --out <blob_dir> \
          [--workers 64] [--res 0.25] [--half 64]
"""
import argparse, glob, lzma, os, pickle, time
import multiprocessing as mp
import numpy as np
import cv2

from nuplan.common.maps.abstract_map import SemanticMapLayer
from nuplan.common.actor_state.tracked_objects_types import AGENT_TYPES

from .token_id import token_to_id

DRIVABLE_LAYERS = [SemanticMapLayer.ROADBLOCK, SemanticMapLayer.INTERSECTION,
                   SemanticMapLayer.DRIVABLE_AREA, SemanticMapLayer.CARPARK_AREA]
LANE_LAYERS = [SemanticMapLayer.LANE, SemanticMapLayer.LANE_CONNECTOR]
LANE_SLOTS = 8          # lane polygons stored per pixel (the most found on one pixel)


def load_manifest_tokens(path):
    """Return the token column from a navsim cache manifest."""
    tokens = set()
    with open(path) as stream:
        if stream.readline().rstrip("\n") != "# navsim-cache-manifest-v1":
            raise ValueError(f"unsupported cache manifest: {path}")
        for line in stream:
            line = line.rstrip("\n")
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) != 2:
                raise ValueError(f"invalid cache manifest entry: {line!r}")
            tokens.add(parts[1])
    return tokens


def filter_metric_paths(paths, manifest_tokens):
    if manifest_tokens is None:
        return paths
    return [path for path in paths if os.path.basename(os.path.dirname(path)) in manifest_tokens]


def _pack(polys, ox, oy):
    """[Polygon] -> flat verts (V,2), per-polygon offsets (P+1,), bboxes (P,4), relative to (ox, oy)."""
    vs, off = [], [0]
    for g in polys:
        if g.is_empty:
            continue
        for gg in (g.geoms if g.geom_type == "MultiPolygon" else [g]):
            c = np.asarray(gg.exterior.coords, np.float64)[:-1] - np.array([ox, oy])
            if len(c) < 3:
                continue
            vs.append(c.astype(np.float64)); off.append(off[-1] + len(c))
    if not vs:
        return np.zeros((0, 2), np.float64), np.zeros(1, np.int32), np.zeros((0, 4), np.float64)
    bb = np.stack([np.array([a[:, 0].min(), a[:, 1].min(), a[:, 0].max(), a[:, 1].max()])
                   for a in vs]).astype(np.float64)
    return np.concatenate(vs), np.asarray(off, np.int32), bb
_CFG = {}


def _px(xy, ox, oy, res, npx):
    return np.stack([(xy[..., 0] - ox) / res + npx / 2.0,
                     (xy[..., 1] - oy) / res + npx / 2.0], -1)


def _fill(polys, ox, oy, res, npx):
    img = np.zeros((npx, npx), np.uint8)
    for g in polys:
        if g.is_empty:
            continue
        for gg in (g.geoms if g.geom_type == "MultiPolygon" else [g]):
            pts = np.round(_px(np.asarray(gg.exterior.coords), ox, oy, res, npx)).astype(np.int32)
            cv2.fillPoly(img, [pts], 1)
    return img


def bake_one(path):
    res, half, out = _CFG["res"], _CFG["half"], _CFG["out"]
    token = os.path.basename(os.path.dirname(path))
    dst = os.path.join(out, token + ".npz")
    if os.path.exists(dst):
        return 0
    with lzma.open(path, "rb") as f:
        mc = pickle.load(f)
    np.savez_compressed(dst, **bake_arrays(mc, res, half))
    return 1


def bake_arrays(mc, res=0.25, half=64.0):
    """One metric cache -> the arrays bake_one writes."""
    npx = int(2 * half / res)
    es = mc.ego_state
    ox, oy = es.rear_axle.x, es.rear_axle.y
    dam = mc.drivable_area_map
    geoms, mtypes, tokens = dam._geometries, dam._map_types, dam._tokens
    dr = [g for g, t in zip(geoms, mtypes) if t in DRIVABLE_LAYERS]
    ln = [g for g, t in zip(geoms, mtypes) if t in LANE_LAYERS]
    rt = [g for g, t, tk in zip(geoms, mtypes, tokens)
          if t in LANE_LAYERS and tk in set(mc.route_lane_ids)]
    isect = [g for g, t in zip(geoms, mtypes) if t == SemanticMapLayer.INTERSECTION]

    drivable = _fill(dr, ox, oy, res, npx).astype(bool)
    onroute = _fill(rt, ox, oy, res, npx).astype(bool)
    intersection = _fill(isect, ox, oy, res, npx).astype(bool)
    # lane-polygon ids per pixel (MULTIPLE_LANES needs polygon identity)
    lane_ids = np.zeros((npx, npx, LANE_SLOTS), np.uint8)
    slot = np.zeros((npx, npx), np.uint8)
    for li, g in enumerate(ln):
        if g.is_empty:
            continue
        one = np.zeros((npx, npx), np.uint8)
        for gg in (g.geoms if g.geom_type == "MultiPolygon" else [g]):
            pts = np.round(_px(np.asarray(gg.exterior.coords), ox, oy, res, npx)).astype(np.int32)
            cv2.fillPoly(one, [pts], 1)
        m = one.astype(bool) & (slot < LANE_SLOTS)
        lane_ids[m, slot[m]] = min(li + 1, 255)
        slot[m] += 1

    obs = mc.observation
    omaps = obs._occupancy_maps
    T = len(omaps)
    all_tok = sorted({tk for om in omaps for tk in om.tokens})
    tidx = {tk: j for j, tk in enumerate(all_tok)}
    N = max(1, len(all_tok))
    corners = np.zeros((T, N, 4, 2), np.float32)
    valid = np.zeros((T, N), bool)
    for t, om in enumerate(omaps):
        for tk, g in zip(om.tokens, om._geometries):
            if tk not in tidx or g.is_empty:
                continue
            c = np.asarray(g.exterior.coords)[:4]
            if c.shape[0] < 4:
                continue
            corners[t, tidx[tk]] = c - np.array([ox, oy])
            valid[t, tidx[tk]] = True
    speed = np.zeros(N, np.float32)
    isagent = np.zeros(N, bool)
    redlight = np.zeros(N, bool)
    # pair_gt is keyed by token_to_id, so the GPU scorer needs the same id per track
    agent_id = np.array([token_to_id(tk) for tk in all_tok] or [0], np.int64)
    rl_tok = str(getattr(obs, "red_light_token", "red_light"))
    for tk, j in tidx.items():
        redlight[j] = rl_tok in tk
        o = obs._unique_objects.get(tk)
        if o is None:
            continue
        v = getattr(o, "velocity", None)
        speed[j] = float(np.hypot(v.x, v.y)) if v is not None else 0.0
        isagent[j] = getattr(o, "tracked_object_type", None) in AGENT_TYPES

    dr_v, dr_o, dr_b = _pack(dr, ox, oy)
    rt_v, rt_o, rt_b = _pack(rt, ox, oy)
    is_v, is_o, is_b = _pack(isect, ox, oy)

    # arc length integrated from the centreline vertices (the parameterisation of LineString.project, as in
    # PDMScorer._calculate_progress)
    cl_xy = np.asarray(mc.centerline.coords, np.float64)
    cl_prog = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(cl_xy, axis=0), axis=1))])
    return dict(
        drv_v=dr_v, drv_off=dr_o, drv_bb=dr_b,
        rte_v=rt_v, rte_off=rt_o, rte_bb=rt_b,
        isc_v=is_v, isc_off=is_o, isc_bb=is_b,
        ego=np.array([ox, oy, es.rear_axle.heading], np.float64),
        drivable=np.packbits(drivable, axis=None),
        onroute=np.packbits(onroute, axis=None),
        intersection=np.packbits(intersection, axis=None),
        lane_ids=lane_ids,
        raster_shape=np.array([npx, npx]), res=np.float32(res), half=np.float32(half),
        # float32: the float16 step at |x| ~ 60 m (~0.06 m) flips marginal box overlaps
        agents=corners.astype(np.float32), agent_valid=valid,
        agent_speed=speed.astype(np.float32),
        agent_isagent=isagent, agent_redlight=redlight, agent_id=agent_id,
        cl_xy=(cl_xy - np.array([ox, oy])).astype(np.float32),
        cl_prog=cl_prog.astype(np.float32),
        pdm_progress=np.float64(np.asarray(mc.pdm_progress).reshape(-1)[0]),
    )


def _init(cfg):
    _CFG.update(cfg)


def _pad_ragged(arrs, axes):
    axes = (axes,) if isinstance(axes, int) else tuple(axes)
    sizes = {axis: max(array.shape[axis] for array in arrs) for axis in axes}
    return np.stack([
        np.pad(array, [
            (0, sizes[axis] - array.shape[axis]) if axis in sizes else (0, 0)
            for axis in range(array.ndim)
        ])
        for array in arrs
    ])


def load_batch(blob_dir, tokens):
    """Stack the per-token blobs for one training batch into the dict gpu_scorer.score wants.
    blob_dir: one directory, or a list of directories searched in order (each token's blob in the first that has it)."""
    if isinstance(blob_dir, (list, tuple)):
        def path(t):
            ps = [os.path.join(d, str(t) + ".npz") for d in blob_dir]
            return next((p for p in ps if os.path.isfile(p)), ps[0])
        return stack_blobs([np.load(path(t)) for t in tokens])
    return stack_blobs([np.load(os.path.join(blob_dir, str(t) + ".npz")) for t in tokens])


def stack_blobs(zs):
    """load_batch on blobs already in hand (npz files or bake_arrays dicts): the arrays gpu_scorer.score reads.
    The drivable / on-route / intersection rasters and pdm_progress the blob also carries are not read."""
    return dict(
        lane_ids=np.stack([z["lane_ids"] for z in zs]),
        agents=_pad_ragged([z["agents"] for z in zs], (0, 1)),
        agent_valid=_pad_ragged([z["agent_valid"] for z in zs], (0, 1)),
        agent_speed=_pad_ragged([z["agent_speed"] for z in zs], 0),
        agent_isagent=_pad_ragged([z["agent_isagent"] for z in zs], 0),
        agent_redlight=_pad_ragged([z["agent_redlight"] for z in zs], 0),
        agent_id=_pad_ragged([z["agent_id"] for z in zs], 0),
        cl_xy=_pad_ragged([z["cl_xy"] for z in zs], 0),
        cl_prog=_pad_ragged([z["cl_prog"] for z in zs], 0),
        # valid centreline length: gpu_scorer masks the zero padding with it
        cl_len=np.array([len(z["cl_prog"]) for z in zs], np.int64),
        res=zs[0]["res"],
        # ragged: polygon counts differ per token, so these stay a per-token list
        polys=[{g: (z[g + "_v"], z[g + "_off"], z[g + "_bb"]) for g in ("drv", "rte", "isc")}
               for z in zs],
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--res", type=float, default=0.25)
    ap.add_argument("--half", type=float, default=64.0)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--token-manifest")
    ap.add_argument("--expected-count", type=int)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    paths = sorted(glob.glob(os.path.join(a.cache, "*/*/*/metric_cache.pkl")))
    manifest_tokens = load_manifest_tokens(a.token_manifest) if a.token_manifest else None
    paths = filter_metric_paths(paths, manifest_tokens)
    if a.expected_count is not None and len(paths) != a.expected_count:
        raise ValueError(f"expected {a.expected_count:,} metric caches, found {len(paths):,}")
    if a.limit:
        paths = paths[: a.limit]
    print(f"baking {len(paths):,} tokens -> {a.out}  ({a.workers} workers)", flush=True)
    t0 = time.time()
    cfg = dict(res=a.res, half=a.half, out=a.out)
    with mp.get_context("spawn").Pool(a.workers, initializer=_init, initargs=(cfg,)) as pool:
        done = 0
        for r in pool.imap_unordered(bake_one, paths, chunksize=8):
            done += 1
            if done % 2000 == 0:
                el = time.time() - t0
                print(f"  {done:,}/{len(paths):,}  {el/60:.1f} min  "
                      f"eta {el/done*(len(paths)-done)/60:.0f} min", flush=True)
    print(f"done in {(time.time()-t0)/60:.1f} min", flush=True)
