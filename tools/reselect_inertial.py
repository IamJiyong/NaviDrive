"""Re-select NaviDrive's navtest plans with the Safety Guardrail score composition and the inertial term, the
selection behind the paper's NAVSIM numbers (test_navsim.sh, stage 2).

Input: the candidates that stage 1 saved (run_evaluation.py candidates_save_name): for every token the 256 candidate
trajectories of the planning set the model ran, their imitation logits, Guardrail sub-score logits and the
prod-composed pair-wise NC / time-wise DAC. Per candidate k:

    score_k = imi * logsig(imitation) + NC * logsig(NC) + DAC * logsig(DAC) + DDC * logsig(DDC) + TLC * logsig(TLC)
              + PwNC * log(PwNC) + TwDAC * log(TwDAC)
              + log(TTC * sig(TTC) + EP * sig(EP) + C * sig(comfort) + LK * sig(LK))
              [+ INERT * log(0.01 + 0.99 * EC_k)]

With --filter the candidates below the Guardrail thresholds (NC, pair-wise NC, DAC, time-wise DAC) are dropped first
(none left: all are kept). EC_k is NAVSIM v2's two-frame extended comfort of candidate k against the plan picked for
the previous frame (the official one-stage adjacency: the frame 0.5 s earlier in the same log); frames without a
previous frame get no inertial term, so frames are picked in time order along each log. Like the official scorer, EC
compares the LQR rollouts of the two plans (NAVSIM v2 PDMSimulator from the metric cache's ego state), so every
candidate is rolled out once (256 at a time, one log per worker).

Run with the NAVSIM v2 code on the path (cwd navsim_v2/, PYTHONPATH=navsim_v2, NAVSIM_DEVKIT_ROOT=navsim_v2):
  python ../tools/reselect_inertial.py --candidates <candidates.pkl> --metric-cache <v2 navtest metric cache>
      --out <predictions.pkl> --weights imi=0.136,NC=30.7,... --filter 0.92,0.92,0.1,0.1 [--workers 16]
"""
import argparse
import multiprocessing as mp
import os
import pickle
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

LIN = ["imi", "NC", "DAC", "DDC", "TLC", "PwNC", "TwDAC"]      # linear in log space
SUM = ["TTC", "EP", "C", "LK"]                                # log of a weighted sum of probabilities
EC_FEATURES = ["acceleration", "jerk", "yaw_rate", "yaw_accel"]
SIM = SAMPLING = LOADER = None


def composed_scores(cands, tokens, weights, filt, device):
    """[N, K] float32 score of every candidate (without the inertial term); -inf for the filtered ones."""
    st = lambda k: torch.from_numpy(np.stack([cands[t][k] for t in tokens]).astype(np.float32)).to(device)
    comp = lambda k: torch.from_numpy(np.stack([np.log(np.maximum(cands[t][k].astype(np.float32), 1e-6))
                                                for t in tokens])).to(device)
    lg = lambda n: st(f"{n}_logit")
    pwnc, twdac = comp("pwnc"), comp("twdac")
    Lc = torch.stack([F.logsigmoid(st("plan_cls")), F.logsigmoid(lg("no_at_fault_collisions")),
                      F.logsigmoid(lg("drivable_area_compliance")), F.logsigmoid(lg("driving_direction_compliance")),
                      F.logsigmoid(lg("traffic_light_compliance")), pwnc, twdac])
    Sc = torch.stack([torch.sigmoid(lg("time_to_collision_within_bound")), torch.sigmoid(lg("ego_progress")),
                      torch.sigmoid(lg("comfort")), torch.sigmoid(lg("lane_keeping"))])
    W = torch.tensor([[weights[k] for k in LIN + SUM]], dtype=torch.float32, device=device)
    s = torch.einsum("bj,jnk->bnk", W[:, :len(LIN)], Lc)
    ws = W[:, len(LIN):]
    if float(ws.sum()) > 0:
        s = s + torch.einsum("bj,jnk->bnk", ws, Sc).log()
    if filt is not None:
        keep = ((torch.sigmoid(lg("no_at_fault_collisions")) >= filt[0]) & (torch.exp(pwnc) >= filt[1])
                & (torch.sigmoid(lg("drivable_area_compliance")) >= filt[2]) & (torch.exp(twdac) >= filt[3]))
        keep |= (~keep.any(-1))[:, None]
        s = torch.where(keep[None], s, torch.tensor(float("-inf"), device=device))
    return s[0].cpu()


def init(metric_cache):
    global SIM, SAMPLING, LOADER
    from hydra import compose, initialize_config_dir
    from hydra.utils import instantiate
    from navsim.common.dataloader import MetricCacheLoader
    cfg_dir = Path(os.environ["NAVSIM_DEVKIT_ROOT"]) / "navsim/planning/script/config/pdm_scoring"
    with initialize_config_dir(config_dir=str(cfg_dir), version_base=None):
        cfg = compose("default_run_pdm_score", overrides=["traffic_agents=non_reactive",
                                                          f"metric_cache_path={metric_cache}"])
    SIM = instantiate(cfg.simulator)
    SAMPLING = SIM.proposal_sampling
    LOADER = MetricCacheLoader(Path(metric_cache))


def ec_features(cache, plans):
    """[2, K, 4, n]: the comfort features of each candidate's LQR rollout over its first and its last part (the two
    overlapping 0.5 s-shifted windows the official two-frame EC compares)."""
    from navsim.common.dataclasses import Trajectory
    from navsim.evaluate.pdm_score import get_trajectory_as_array, transform_trajectory
    from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_comfort_metrics import extract_features
    init_state = cache.ego_state
    t0 = init_state.time_point
    states = np.stack([get_trajectory_as_array(transform_trajectory(Trajectory(x), init_state), SAMPLING, t0)
                       for x in plans])
    sim = SIM.simulate_proposals(states, init_state)
    shift = round(.5 / SAMPLING.interval_length)
    times = np.arange(sim.shape[1] - shift) * SAMPLING.interval_length
    first, last = extract_features(sim[:, :-shift], times), extract_features(sim[:, shift:], times)
    return np.stack([np.stack([first[k] for k in EC_FEATURES], 1),
                     np.stack([last[k] for k in EC_FEATURES], 1)], 0).astype(np.float64)


def select_log(task):
    """Picks of one log's frames: plain argmax for frames without a previous frame, then frame by frame in time order
    with the inertial term against the previous frame's pick."""
    from navsim.common.enums import SceneFrameType
    from navsim.planning.script.run_pdm_score_one_stage import infer_start_adjacent_mapping
    from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_comfort_metrics import (
        acceleration_threshold, calculate_rms, jerk_threshold, yaw_accel_threshold, yaw_rate_threshold)
    import pandas as pd
    tokens, plans, scores, inert = task
    thresholds = [acceleration_threshold, jerk_threshold, yaw_rate_threshold, yaw_accel_threshold]
    rows, feats = [], {}
    for t in tokens:
        cache = LOADER.get_from_token(t)
        rows.append(dict(token=t, log_name=cache.log_name, start_time=float(cache.timepoint.time_s),
                         frame_type=cache.scene_type))
        if inert > 0:
            feats[t] = ec_features(cache, plans[t])
    parent = infer_start_adjacent_mapping(pd.DataFrame(rows))
    assert all(r["frame_type"] == SceneFrameType.ORIGINAL for r in rows if r["token"] in parent)
    pick = {}
    for r in sorted(rows, key=lambda r: r["start_time"]):    # a frame's previous frame is always picked before it
        t = r["token"]
        s = scores[t]
        if inert > 0 and t in parent:
            last = feats[parent[t]][1][pick[parent[t]]]             # [4, n] previous pick, shifted part
            first = feats[t][0]                                      # [K, 4, n]
            ec = np.logical_and.reduce([calculate_rms(first[:, f] - last[f][None]) <= th
                                        for f, th in enumerate(thresholds)])
            s = s + torch.tensor(inert, dtype=torch.float32) * torch.log(0.01 + 0.99 * torch.from_numpy(ec).float())
        pick[t] = int(s.argmax())
    return pick, len(parent)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--candidates", required=True)
    ap.add_argument("--metric-cache", required=True, help="NAVSIM v2 navtest metric cache (cache.sh step 3)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--weights", required=True, help="comma list name=value of " + ",".join(LIN + SUM + ["INERT"]))
    ap.add_argument("--filter", default="none", help="nc,pwnc,dac,twdac thresholds, or none")
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    weights = {k: float(v) for k, v in (kv.split("=") for kv in a.weights.split(","))}
    unknown = set(weights) - set(LIN + SUM + ["INERT"])
    assert not unknown and set(LIN + SUM) <= set(weights), f"weights need {LIN + SUM} (+ INERT), got {sorted(weights)}"
    inert = float(weights.get("INERT", 0.0))
    filt = None if a.filter == "none" else [float(x) for x in a.filter.split(",")]
    started = time.time()

    with open(a.candidates, "rb") as f:
        cands = pickle.load(f)
    tokens = sorted(cands)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    s = composed_scores(cands, tokens, weights, filt, device)
    scores = {t: s[i] for i, t in enumerate(tokens)}

    init(a.metric_cache)
    missing = [t for t in tokens if t not in LOADER.metric_cache_paths]
    assert not missing, f"{len(missing)} tokens have no metric cache in {a.metric_cache} (e.g. {missing[:3]})"
    by_log = defaultdict(list)
    for t in tokens:
        by_log[Path(LOADER.metric_cache_paths[t]).parts[-4]].append(t)
    tasks = [(ts, {t: cands[t]["plan_reg"] for t in ts}, {t: scores[t] for t in ts}, inert) for ts in by_log.values()]
    picks, pairs = {}, 0
    with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("fork"), initializer=init,
                             initargs=(a.metric_cache,)) as pool:
        for p, n in pool.map(select_log, tasks):
            picks.update(p)
            pairs += n
    preds = {t: np.asarray(cands[t]["plan_reg"][picks[t]], dtype=np.float32) for t in tokens}
    with open(a.out, "wb") as f:
        pickle.dump(preds, f)
    print(f"re-selected {len(preds)} tokens ({pairs} with a previous frame, {len(by_log)} logs) in "
          f"{time.time() - started:.0f} s -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
