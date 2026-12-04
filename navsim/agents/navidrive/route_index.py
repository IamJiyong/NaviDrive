"""Route targets per token, read from a route index file (route_index).

Each sample's route is the drive's SD route on the SD map (sd_map_dir), resampled from the ego position:
  targets["route_centerline"]       (P, 5) float32  ego frame [x, y, dx, dy, heading], points 1 m apart, 0 where invalid
  targets["route_centerline_mask"]  (P,) bool       point and its successor lie on the route
  targets["route_sd_seg_keys"]      (K,) int64      sorted sd_segment_key of the raw SD-map segments the route runs along
                                                   (preprocess turns them into the SD-map points' route_flag)
The routes are not computed here: an index file holds them for one split, exported from that split's dataset cache
(`python -m navsim.agents.navidrive.route_index <cache split dir> <out.npz>`), so a cache rebuilt from it
holds exactly the route targets the model was trained and evaluated with.

File (.npz): tokens (N,) str, route_centerline (N, P, 5) float32, route_centerline_mask (N, P) bool,
route_sd_seg_keys (sum K,) int64 and route_sd_seg_key_offsets (N + 1,) int64 (token i: keys[offsets[i]:offsets[i + 1]]).
"""
import gzip
import pickle
import sys
from pathlib import Path
from typing import Dict

import numpy as np
import torch

_INDEX_CACHE: Dict[str, dict] = {}


def load_index(path: str) -> dict:
    """Load (once per process) the route index: its arrays plus {token: row}."""
    if path not in _INDEX_CACHE:
        with np.load(path) as data:
            index = {key: data[key] for key in data.files}
        index["row"] = {str(token): row for row, token in enumerate(index["tokens"])}
        _INDEX_CACHE[path] = index
    return _INDEX_CACHE[path]


def route_targets(path: str, token: str) -> Dict[str, torch.Tensor]:
    """The route targets of `token` (copies, so a cached target does not pickle the whole index)."""
    index = load_index(path)
    row = index["row"].get(token)
    if row is None:
        raise KeyError(f"token {token} is not in the route index {path} (route_index must be this split's file)")
    start, end = index["route_sd_seg_key_offsets"][row:row + 2]
    return {
        "route_centerline": torch.from_numpy(index["route_centerline"][row].copy()),
        "route_centerline_mask": torch.from_numpy(index["route_centerline_mask"][row].copy()),
        "route_sd_seg_keys": torch.from_numpy(index["route_sd_seg_keys"][start:end].copy()),
    }


def export_index(cache_split_dir: str, out_path: str) -> None:
    """Write the route index of every <log>/<token>/transfuser_target.gz under a dataset cache split directory."""
    targets = sorted(Path(cache_split_dir).glob("*/*/transfuser_target.gz"), key=lambda p: p.parent.name)
    tokens = [p.parent.name for p in targets]
    assert len(set(tokens)) == len(tokens), "a token is cached under two logs"
    centerline, mask, keys = [], [], []
    for path in targets:
        with gzip.open(path, "rb") as f:
            target = pickle.load(f)
        centerline.append(target["route_centerline"].numpy())
        mask.append(target["route_centerline_mask"].numpy())
        keys.append(target["route_sd_seg_keys"].numpy())
    np.savez_compressed(
        out_path,
        tokens=np.asarray(tokens),
        route_centerline=np.stack(centerline).astype(np.float32, copy=False),
        route_centerline_mask=np.stack(mask).astype(bool, copy=False),
        route_sd_seg_keys=np.concatenate(keys).astype(np.int64, copy=False),
        route_sd_seg_key_offsets=np.cumsum([0] + [len(k) for k in keys], dtype=np.int64),
    )
    print(f"{out_path}: {len(tokens)} tokens")


if __name__ == "__main__":
    export_index(sys.argv[1], sys.argv[2])
