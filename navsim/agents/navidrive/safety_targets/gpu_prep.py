"""CPU half of the safety-target scoring, per token on the Ray pool: the PDM LQR + kinematic-bicycle simulation of
the proposals, comfort (it reads the simulated accelerations) and TLC (red-light areas are lane-connector polygons, not
blob boxes). gpu_scorer.score() computes the other sub-scores (NC, DAC, EP, TTC, DDC, LK, PwNC / TwDAC GT) from the
simulated poses.

`get_sim_states` is the worker_map entry point.
"""
import numpy as np
from nuplan.planning.simulation.planner.ml_planner.transform_utils import (
    _get_fixed_timesteps, _se2_vel_acc_to_ego_state)
from nuplan.common.actor_state.state_representation import StateSE2
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator
from navsim.planning.simulation.planner.pdm_planner.utils.pdm_array_representation import (
    ego_state_to_state_array)

# LQR tracker + kinematic bicycle at the PDM scorer's 4 s / 0.1 s proposal sampling
simulator = PDMSimulator(TrajectorySampling(num_poses=40, interval_length=0.1))


def prep_states_batch(poses, initial_ego_state, proposal_sampling, future_sampling=None):
    """poses (K,P,3) ego-frame -> (K,41,11) global state arrays, interpolated as the PDM scorer does per proposal."""
    from navsim.common.dataclasses import Trajectory
    if future_sampling is None:
        future_sampling = Trajectory(poses[0]).trajectory_sampling
    future_horizon = future_sampling.time_horizon
    future_interval = future_sampling.interval_length
    K, P = poses.shape[0], poses.shape[1]
    timesteps = _get_fixed_timesteps(initial_ego_state, future_horizon, future_interval)

    init_arr = ego_state_to_state_array(initial_ego_state)                       # (11,)
    tmpl = np.stack([ego_state_to_state_array(
        _se2_vel_acc_to_ego_state(StateSE2(0.0, 0.0, 0.0), [0.0, 0.0], [0.0, 0.0], ts,
                                  initial_ego_state.car_footprint.vehicle_parameters))
        for ts in timesteps])                                                    # (P,11)

    o = initial_ego_state.rear_axle
    c, s = np.cos(o.heading), np.sin(o.heading)
    xy = poses[..., :2].astype(np.float64)
    abs_xy = np.stack([o.x + c * xy[..., 0] - s * xy[..., 1],
                       o.y + s * xy[..., 0] + c * xy[..., 1]], -1)
    abs_h = poses[..., 2].astype(np.float64) + o.heading

    knots = np.broadcast_to(tmpl, (K, P, 11)).copy()
    knots[..., 0], knots[..., 1], knots[..., 2] = abs_xy[..., 0], abs_xy[..., 1], abs_h
    knots = np.concatenate([np.broadcast_to(init_arr, (K, 1, 11)), knots], 1)    # (K,9,11)

    t_knot = np.concatenate([[0.0], np.arange(1, P + 1) * future_interval])
    t_out = np.arange(proposal_sampling.num_poses + 1) * proposal_sampling.interval_length
    idx = np.clip(np.searchsorted(t_knot, t_out, "right") - 1, 0, len(t_knot) - 2)
    w = ((t_out - t_knot[idx]) / (t_knot[idx + 1] - t_knot[idx]))[None, :, None]

    lo, hi = knots[:, idx], knots[:, idx + 1]
    out = lo + w * (hi - lo)
    # heading: interpolated on the unwrapped angle (AngularInterpolator), then wrapped to [-pi, pi] (StateSE2);
    # unwrapped headings make the LQR fit diverge
    hu = np.unwrap(knots[..., 2], axis=1)
    h = hu[:, idx] + w[..., 0] * (hu[:, idx + 1] - hu[:, idx])
    out[..., 2] = np.arctan2(np.sin(h), np.cos(h))
    return out


def get_sim_states(args):
    """worker_map entry point: one sim_from_cache result per {"token": metric cache path, "poses": (K,P,3)}."""
    return [_sim_one(a["token"], a["poses"]) for a in args]


def _traffic_light_compliance(sim, metric_cache):
    """(K,41,11) simulated states -> (K,) TLC: 0 when the ego footprint touches a red-light lane connector at any step."""
    from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
    from navsim.planning.simulation.planner.pdm_planner.utils.pdm_array_representation import (
        coords_array_to_polygon_array, state_array_to_coords_array)

    obs = metric_cache.observation
    ego_polygons = coords_array_to_polygon_array(
        state_array_to_coords_array(sim, get_pacifica_parameters()))
    tlc = np.ones(sim.shape[0], dtype=np.float64)
    for time_idx in range(sim.shape[1]):
        hit = obs[time_idx].query(ego_polygons[:, time_idx], predicate="intersects")
        for k, g in zip(hit[0], hit[1]):
            if obs[time_idx].tokens[g].startswith(obs.red_light_token):
                tlc[k] = 0.0
    return tlc


def _sim_one(metric_cache_path, poses):
    import lzma
    import pickle

    with lzma.open(metric_cache_path, "rb") as f:
        metric_cache = pickle.load(f)
    return sim_from_cache(metric_cache, poses)


def sim_from_cache(metric_cache, poses):
    """(K,P,3) ego-frame poses -> dict(sim=(K,41,4) [x, y, heading, speed] with the ego origin
    subtracted, comfort=(K,), tlc=(K,))."""
    from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import StateIndex
    from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_comfort_metrics import (
        ego_is_comfortable)

    es = metric_cache.ego_state
    states = prep_states_batch(np.asarray(poses, np.float32), es, simulator.proposal_sampling)
    sim = simulator.simulate_proposals(states, es)
    ts = np.arange(sim.shape[1]).astype(np.float64) * simulator.proposal_sampling.interval_length
    comfort = ego_is_comfortable(sim, ts).all(-1).astype(np.float32)
    spd = np.hypot(sim[..., StateIndex.VELOCITY_X], sim[..., StateIndex.VELOCITY_Y])
    # subtract the ego origin in float64 before any float32 cast (float32 step at |x| ~ 6.6e5 m: 0.0625 m)
    rel = sim[..., :3].astype(np.float64).copy()
    rel[..., 0] -= es.rear_axle.x
    rel[..., 1] -= es.rear_axle.y
    out = np.concatenate([rel, spd[..., None].astype(np.float64)], -1)
    return {"sim": out, "comfort": comfort, "tlc": _traffic_light_compliance(sim, metric_cache)}
