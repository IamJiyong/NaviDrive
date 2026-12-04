"""Meta-action label per sample (meta_action_pred), joined by token at load time (not cached).

The per-frame labels are not computed here; they are read from meta_action_per_token.pkl,
{"labels": {id: name}, "tokens": {token: {"label": 0..4, ...}}, "logs": {log: {"tokens": [...], "labels": [...]}}}
(frames of a log in time order, 2 Hz). A frame's label is what the ego is doing at that frame; the training target
widens each action run by `pre` frames backward (derive_labels).
  targets["meta_action"]  int64 0 LK, 1 LT, 2 RT, 3 LLC, 4 RLC (see modules/intent_guide.py),
                          -1 token not in the index (ignored by the loss)
"""
import pickle
from typing import Dict, List, Tuple

import torch

_INDEX_CACHE: Dict[Tuple, Dict[str, int]] = {}


def _runs(a: List[int]) -> List[Tuple[int, int, int]]:
    out, s = [], 0
    for i in range(1, len(a) + 1):
        if i == len(a) or a[i] != a[s]:
            out.append((s, i, a[s]))
            s = i
    return out


def derive_labels(lab: List[int], pre: int) -> List[int]:
    """Training labels of one log: each action run is extended backward over the `pre` frames before it, later runs
    overwrite. pre = 0 returns lab unchanged."""
    out = list(lab)
    for s, e, l in _runs(list(out)):
        if l:
            for i in range(s - 1, max(0, s - pre) - 1, -1):
                out[i] = l
    return out


def load_index(path: str, pre: int) -> Dict[str, int]:
    """Load (once per process) {token: training label}; the per-token extras are dropped to keep worker memory low."""
    key = (path, pre)
    if key not in _INDEX_CACHE:
        with open(path, "rb") as f:
            data = pickle.load(f)
        index = {}
        for rec in data["logs"].values():
            index.update(zip(rec["tokens"], derive_labels([int(l) for l in rec["labels"]], pre)))
        del data
        _INDEX_CACHE[key] = index
    return _INDEX_CACHE[key]


def attach_meta_action(path: str, token: str, targets: dict, pre: int) -> None:
    label = load_index(path, pre).get(token, -1)
    targets["meta_action"] = torch.tensor(label, dtype=torch.int64)
