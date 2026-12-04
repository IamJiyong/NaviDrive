"""Batched EPDMS sub-scores on the GPU: the Safety Guardrail training targets.

Follows the navsim v2 PDM scorer [NC, DAC, EP, TTC, comfort, DDC, TLC, LK, final] (DDC ignores oncoming progress inside
an intersection, EP is decoupled), reading the per-token arrays of static_blob.py instead of the metric-cache pickle.
The LQR simulation, comfort and TLC come from the CPU (gpu_prep: `sim_states`, `comfort_cpu`, `tlc_cpu`) and containment
is an exact point-in-polygon test; the approximations are the at-fault collision classification (a geometric
front/lateral test instead of nuPlan's per-track bookkeeping) and MULTIPLE_LANES (a lane-id raster of at most
LANE_SLOTS polygons per pixel).

Shapes are (B, K, T, ...) with B tokens, K proposals, T=41 simulated steps.
"""
import math
import numpy as np
import torch

# Pacifica, matching the VehicleParameters the scorer uses
HALF_L, HALF_W, REAR2C = 2.588, 1.1485, 1.461
DT = 0.1
NT = 41
STOPPED_SPEED = 5e-3
PROGRESS_THRESHOLD = 5.0
TTC_FUTURE_IDCS = (0, 3, 6, 9)
LK_LIMIT = 0.5                                   # [m] navsim v2 PDMScorerConfig.lane_keeping_deviation_limit
LK_STEPS = int(math.ceil(2.0 / DT))              # lane_keeping_horizon_window / interval_length


def _corners(states):
    """(B,K,T,3) rear-axle poses -> centre (B,K,T,2) and 4 corners (B,K,T,4,2)."""
    x, y, h = states[..., 0], states[..., 1], states[..., 2]
    c, s = torch.cos(h), torch.sin(h)
    cx, cy = x + REAR2C * c, y + REAR2C * s
    lon = torch.tensor([HALF_L, HALF_L, -HALF_L, -HALF_L], device=states.device)
    lat = torch.tensor([HALF_W, -HALF_W, -HALF_W, HALF_W], device=states.device)
    px = cx[..., None] + lon * c[..., None] - lat * s[..., None]
    py = cy[..., None] + lon * s[..., None] + lat * c[..., None]
    return torch.stack([cx, cy], -1), torch.stack([px, py], -1)


EGO_HALF_DIAG = math.hypot(HALF_L, HALF_W)


def _prefilter(ag, av, aspd, centre, speed):
    """Drop agents that provably cannot touch any candidate (scores are unchanged).

    The candidates at step t lie in a disc (c0, r), so min_k |ego_k - a| >= |c0 - a| - r; an agent is dropped only
    when this bound exceeds the largest separation at which the two boxes could overlap, TTC forward shift and
    observation look-ahead included.
    """
    B, Tobs = ag.shape[0], ag.shape[1]
    T = centre.shape[2]
    acen = ag.mean(-2)                                                    # (B,Tobs,N,2)
    a_half = (ag - acen.unsqueeze(-2)).norm(dim=-1).amax(-1).amax(1)      # (B,N)
    c0 = centre.mean(1)                                                   # (B,T,2)
    r = (centre - c0.unsqueeze(1)).norm(dim=-1).amax(1)                   # (B,T)
    shift = speed.amax() * max(TTC_FUTURE_IDCS) * DT
    ar = torch.arange(T, device=ag.device)
    bound = None
    for f in TTC_FUTURE_IDCS:
        d = (c0.unsqueeze(2) - acen[:, (ar + f).clamp(max=Tobs - 1)]).norm(dim=-1) - r.unsqueeze(-1)
        bound = d.amin(1) if bound is None else torch.minimum(bound, d.amin(1))
    keep = (bound < (EGO_HALF_DIAG + a_half + shift)) & av.any(1)
    M = int(keep.sum(1).amax().clamp(min=1))
    order = torch.argsort(bound.masked_fill(~keep, float("inf")), dim=1)[:, :M]
    bi = torch.arange(B, device=ag.device)[:, None]
    return (ag[bi, :, order].permute(0, 2, 1, 3, 4).contiguous(),
            av[bi, :, order].permute(0, 2, 1).contiguous(),
            aspd[bi, order], order)


def _seg_hits_quad(p0, p1, quads):
    """segment p0->p1 (B,K,T,2) vs quads (B,T,N,4,2) -> (B,K,T,N).

    The front-bumper rule is a LineString/Polygon intersection: true when the segment crosses
    any quad edge, or lies wholly inside it. Endpoint containment covers the second case.
    """
    A = p0.unsqueeze(3); Bp = p1.unsqueeze(3)                    # (B,K,T,1,2)
    Q = quads.unsqueeze(1)                                       # (B,1,T,N,4,2)
    C = Q; D = Q[..., [1, 2, 3, 0], :]
    cross = lambda u, v: u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]
    d1 = cross(D - C, A.unsqueeze(-2) - C)
    d2 = cross(D - C, Bp.unsqueeze(-2) - C)
    d3 = cross((Bp - A).unsqueeze(-2), C - A.unsqueeze(-2))
    d4 = cross((Bp - A).unsqueeze(-2), D - A.unsqueeze(-2))
    crosses = (((d1 > 0) != (d2 > 0)) & ((d3 > 0) != (d4 > 0))).any(-1)
    inside = lambda P: (cross(D - C, P.unsqueeze(-2) - C) >= 0).all(-1) | \
                       (cross(D - C, P.unsqueeze(-2) - C) <= 0).all(-1)
    return crosses | inside(A) | inside(Bp)


def _contains_any(pts, packed, device):
    """pts (...,2) in the ego-origin frame -> bool, is the point inside ANY of the packed polygons.

    Exact: a bounding-box test selects the candidate (point, polygon) pairs, which then run a crossing-number test.
    """
    verts, off, bb = packed
    P = len(off) - 1
    shape = pts.shape[:-1]
    q = pts.reshape(-1, 2).double()
    if P == 0 or q.numel() == 0:
        return torch.zeros(shape, dtype=torch.bool, device=device)

    cand = ((q[:, None, 0] >= bb[None, :, 0]) & (q[:, None, 0] <= bb[None, :, 2]) &
            (q[:, None, 1] >= bb[None, :, 1]) & (q[:, None, 1] <= bb[None, :, 3]))
    qi, pi = cand.nonzero(as_tuple=True)
    if qi.numel() == 0:
        return torch.zeros(shape, dtype=torch.bool, device=device)

    # gather the candidate polygons into one padded (M, Vmax, 2) block
    lens = (off[1:] - off[:-1])
    L = lens[pi]                                                   # (M,)
    Vmax = int(lens.max())
    ar = torch.arange(Vmax, device=device)
    idx = off[pi][:, None] + ar[None, :]                           # (M,Vmax)
    valid = ar[None, :] < L[:, None]
    idx = idx.clamp(max=verts.shape[0] - 1)
    A = verts[idx]                                                 # (M,Vmax,2)
    nxt = torch.where(ar[None, :] + 1 < L[:, None], ar[None, :] + 1,
                      torch.zeros_like(ar)[None, :])               # wrap to vertex 0
    B = verts[(off[pi][:, None] + nxt).clamp(max=verts.shape[0] - 1)]

    # crossing number: count edges the upward ray from the point crosses
    px = q[qi][:, None, 0]; py = q[qi][:, None, 1]
    ay, by = A[..., 1], B[..., 1]
    straddle = ((ay > py) != (by > py)) & valid
    xint = A[..., 0] + (py - ay) * (B[..., 0] - A[..., 0]) / torch.where(
        (by - ay).abs() < 1e-12, torch.full_like(by, 1e-12), by - ay)
    inside_pair = ((straddle & (px < xint)).sum(-1) % 2) == 1       # (M,)

    out = torch.zeros(q.shape[0], dtype=torch.int32, device=device)
    out.scatter_reduce_(0, qi, inside_pair.int(), reduce="amax", include_self=True)
    return (out > 0).reshape(shape)


def _contains_batch(pts, polys, key, dev, cache):
    """(B,...,2) -> (B,...) bool. Polygon counts differ per token, so this walks the batch."""
    outs = []
    for b in range(pts.shape[0]):
        k = (b, key)
        if k not in cache:
            cache[k] = _packed_to_dev(polys[b][key], dev)
        outs.append(_contains_any(pts[b], cache[k], dev))
    return torch.stack(outs)


def _packed_to_dev(pk, dev):
    # float64 throughout the containment test (points near polygon edges)
    v, o, b = pk
    return (torch.as_tensor(np.asarray(v, np.float64), device=dev),
            torch.as_tensor(np.asarray(o, np.int64), device=dev),
            torch.as_tensor(np.asarray(b, np.float64), device=dev))


def _sat_any(ego, agents, avalid):
    """ego (B,K,T,4,2) vs agents (B,T,N,4,2) -> (B,K,T,N) overlap by separating axis."""
    A = ego.unsqueeze(3)                                   # (B,K,T,1,4,2)
    Bx = agents.unsqueeze(1)                               # (B,1,T,N,4,2)
    sep = None
    for P in (A, Bx):
        e = P[..., [1, 2, 3, 0], :] - P
        n = torch.stack([-e[..., 1], e[..., 0]], -1)       # (...,4,2) normals
        pa = (A.unsqueeze(-3) * n.unsqueeze(-2)).sum(-1)      # (...,axes,points)
        pb = (Bx.unsqueeze(-3) * n.unsqueeze(-2)).sum(-1)
        gap = ((pa.min(-1).values > pb.max(-1).values) |
               (pb.min(-1).values > pa.max(-1).values)).any(-1)
        sep = gap if sep is None else (sep | gap)
    return (~sep) & avalid.unsqueeze(1)


def _lane_ids_at(pts, lane_ids, res):
    """pts (B,K,T,4,2) -> (B,K,T,4,slots) ids of the lane polygons covering each corner."""
    B, n = lane_ids.shape[0], lane_ids.shape[1]
    col = (pts[..., 0] / res + n / 2.0).round().long().clamp(0, n - 1)
    row = (pts[..., 1] / res + n / 2.0).round().long().clamp(0, n - 1)
    bi = torch.arange(B, device=pts.device).view(B, 1, 1, 1).expand(row.shape)
    return lane_ids[bi, row, col]


def _multiple_lanes(ids):
    """Exactly nuPlan's MULTIPLE_LANES: more than one lane polygon holds at least one corner,
    AND no single polygon holds all four. ids is (B,K,T,4,slots), 0 meaning empty."""
    B, K, T, C, Sl = ids.shape
    flat = ids.reshape(B, K, T, C * Sl).long()
    nz = flat > 0
    eq = flat.unsqueeze(-1) == flat.unsqueeze(-2)
    j = torch.arange(C * Sl, device=ids.device)
    earlier = (j.view(-1, 1) > j.view(1, -1))
    dup = (eq & earlier & nz.unsqueeze(-2)).any(-1)          # this id already seen earlier
    n_distinct = (nz & ~dup).sum(-1)
    c0 = ids[..., 0, :].long()
    has = lambda c: (c0.unsqueeze(-1) == c.unsqueeze(-2).long()).any(-1)
    all_four = ((c0 > 0) & has(ids[..., 1, :]) & has(ids[..., 2, :]) & has(ids[..., 3, :])).any(-1)
    return (n_distinct > 1) & (~all_four)


def _progress(pts, cl_xy, cl_prog, cl_len):
    """pts (B,K,2) -> arc length along the centreline polyline (B,K).

    Projects onto the segments, as shapely does.
    """
    # the zero padding of shorter centrelines sits at (0, 0) = the trajectory start: mask it
    vtx = (torch.arange(cl_xy.shape[1], device=cl_xy.device)[None, :]
           < cl_len.to(cl_xy.device)[:, None])          # (B,L)
    a, b = cl_xy[:, :-1], cl_xy[:, 1:]                      # (B,L-1,2)
    ab = b - a
    denom = (ab * ab).sum(-1).clamp_min(1e-9)               # (B,L-1)
    ap = pts.unsqueeze(2) - a.unsqueeze(1)                  # (B,K,L-1,2)
    u = ((ap * ab.unsqueeze(1)).sum(-1) / denom.unsqueeze(1)).clamp(0.0, 1.0)
    proj = a.unsqueeze(1) + u.unsqueeze(-1) * ab.unsqueeze(1)
    dist = (pts.unsqueeze(2) - proj).pow(2).sum(-1)          # (B,K,L-1)
    seg = vtx[:, :-1] & vtx[:, 1:]                           # both end vertices valid
    dist = dist.masked_fill(~seg[:, None, :], float("inf"))
    j = dist.argmin(-1)                                      # (B,K) best segment
    p0 = cl_prog[:, :-1].gather(1, j)
    p1 = cl_prog[:, 1:].gather(1, j)
    return p0 + u.gather(2, j.unsqueeze(-1)).squeeze(-1) * (p1 - p0)


def _lane_keeping(centre, in_isect, cl_xy, cl_len):
    """centre (B,K,T,2), in_isect (B,K,T) -> (B,K) LK, following navsim v2 PDMScorer._calculate_lane_keeping.

    A step inside an intersection is skipped, not a reset: the consecutive count carries over it.
    """
    B, K, T, _ = centre.shape
    a, b = cl_xy[:, :-1], cl_xy[:, 1:]                       # (B,L-1,2)
    ab = b - a
    denom = (ab * ab).sum(-1).clamp_min(1e-12)
    vtx = torch.arange(cl_xy.shape[1], device=cl_xy.device)[None, :] < cl_len[:, None]
    seg = vtx[:, :-1] & vtx[:, 1:]
    cnt = torch.zeros(B, K, dtype=torch.long, device=centre.device)
    fail = torch.zeros(B, K, dtype=torch.bool, device=centre.device)
    for t in range(T):                                        # per step keeps it (B,K,L-1)
        ap = centre[:, :, t].unsqueeze(2) - a.unsqueeze(1)
        u = ((ap * ab.unsqueeze(1)).sum(-1) / denom.unsqueeze(1)).clamp(0.0, 1.0)
        d = (ap - u.unsqueeze(-1) * ab.unsqueeze(1)).pow(2).sum(-1)
        d = d.masked_fill(~seg[:, None, :], float("inf"))
        exceed = d.amin(-1).sqrt() > LK_LIMIT
        cnt = torch.where(in_isect[:, :, t], cnt, torch.where(exceed, cnt + 1, torch.zeros_like(cnt)))
        fail |= cnt >= LK_STEPS
    return (~fail).float()


def _pose_bins(n_steps, num_pose, dev):
    """0.1 s step s (1..n_steps) -> the model pose it falls in."""
    ratio = n_steps // num_pose
    return (torch.arange(n_steps, device=dev) // ratio).clamp(max=num_pose - 1)


@torch.no_grad()
def score(S, sim_states, comfort_cpu, tlc_cpu, num_pose, device="cuda"):
    """EPDMS sub-scores of the K simulated proposals of B tokens -> dict of (B,K) sub-scores plus
    "pair_gt" / "twdac_gt" (per token, per proposal) binned into num_pose model poses.

    S: static_blob.load_batch of the B tokens. sim_states (B,K,41,4) float64: the poses the real
    LQR + kinematic-bicycle simulator produced (gpu_prep), expressed like the static arrays are,
    i.e. global heading with the ego origin subtracted, and the simulated speed as the 4th
    channel: the CPU's TTC projects the ego forward with hypot(VELOCITY_X, VELOCITY_Y) from the
    state array, not with a position difference. comfort_cpu / tlc_cpu (B,K): from gpu_prep.
    """
    dev = torch.device(device)
    a = np.asarray(sim_states)
    st64 = torch.as_tensor(a[..., :3], device=dev)
    st = torch.as_tensor(np.asarray(sim_states, np.float32), device=dev)
    B, K = st.shape[:2]
    speed, st = st[..., 3], st[..., :3].contiguous()

    centre, corn = _corners(st)
    # exact containment uses the float64 poses
    centre_q, corn_q = _corners(st64)
    res = float(S["res"])

    _pc = {}
    corner_drv = _contains_batch(corn_q, S["polys"], "drv", dev, _pc)
    off_road = (~corner_drv).any(-1)
    # MULTIPLE_LANES needs lane-polygon identity: the lane-id raster (the only approximate area test)
    lid = torch.as_tensor(S["lane_ids"], device=dev)                 # (B,H,W,slots)
    ids = _lane_ids_at(corn, lid, res)                   # (B,K,T,4,slots)
    multi_lane = _multiple_lanes(ids)
    oncoming = ~_contains_batch(centre_q, S["polys"], "rte", dev, _pc)
    dac = (~off_road.any(-1)).float()

    ag = torch.as_tensor(np.asarray(S["agents"], np.float32), device=dev)
    av = torch.as_tensor(S["agent_valid"], device=dev)
    aspd = torch.as_tensor(np.asarray(S["agent_speed"], np.float32), device=dev)

    ag, av, aspd, keep_idx = _prefilter(ag, av, aspd, centre, speed)
    # the observation runs longer than the ego horizon (it must cover the TTC look-ahead)
    ag0, av0 = ag[:, :NT], av[:, :NT]
    hit = _sat_any(corn, ag0, av0)                                    # (B,K,T,N)
    rl = torch.as_tensor(S["agent_redlight"], device=dev)
    rl = rl.gather(1, keep_idx)
    hit = hit & (~rl).view(B, 1, 1, -1)      # red-light boxes are not collidable objects

    # nuPlan's classification, in its own order of precedence (pdm_scorer_utils.get_collision_type):
    #   ego stopped            -> STOPPED_EGO,    never at fault
    #   track stopped          -> STOPPED_TRACK,  at fault
    #   agent behind (>150 deg) -> ACTIVE_REAR,   not at fault
    #   front bumper touches   -> ACTIVE_FRONT,   at fault
    #   otherwise              -> ACTIVE_LATERAL, at fault only in multi-lane / off-road
    # Bearing is measured from the REAR AXLE pose, not the box centre.
    acen = ag0.mean(-2).unsqueeze(1)                                   # (B,1,T,N,2)
    rel = acen - st[..., :2].unsqueeze(3)
    ang = torch.atan2(rel[..., 1], rel[..., 0]) - st[..., 2].unsqueeze(-1)
    ang = torch.atan2(torch.sin(ang), torch.cos(ang)).abs()
    behind = ang > math.radians(150.0)
    ego_stopped = (speed <= 0.05).unsqueeze(-1)
    trk_stopped = (aspd <= 0.05).view(B, 1, 1, -1)
    front = _seg_hits_quad(corn[..., 0, :], corn[..., 1, :], ag0)      # front-left -> front-right
    bad_area = (off_road | multi_lane).unsqueeze(-1)

    at_fault = (~ego_stopped) & torch.where(
        trk_stopped, torch.ones_like(behind),
        torch.where(behind, torch.zeros_like(behind),
                    torch.where(front, torch.ones_like(behind), bad_area.expand_as(behind))))

    # nuPlan drops a track from all later steps once it has had a not-at-fault collision, and an
    # at-fault verdict only ever lowers the score, so only the FIRST contact per track decides.
    first = hit & (hit.cumsum(2) == 1)
    bad = first & at_fault
    # pair_gt keeps EVERY at-fault contact: the CPU retires a track only on a not-at-fault
    # one, so an at-fault track re-enters at each later step it still touches.
    nonfault = hit & ~at_fault
    retired = (nonfault.cumsum(2) - nonfault.long()) > 0
    pair_hits = hit & at_fault & ~retired
    aid = torch.as_tensor(np.asarray(S["agent_id"], np.int64), device=dev)
    aid = aid.gather(1, keep_idx)
    isag = torch.as_tensor(S["agent_isagent"], device=dev)
    isag = isag.gather(1, keep_idx)
    # score 0.0 against an AGENT_TYPE, 0.5 against a static object
    per = torch.where(isag.view(B, 1, 1, -1), torch.zeros_like(hit, dtype=torch.float32),
                      torch.full_like(hit, 0.5, dtype=torch.float32))
    nc = torch.where(bad, per, torch.ones_like(per)).amin(-1).amin(-1)

    # TTC, following _calculate_ttc exactly. The CPU walks (time_idx, future_idx) in that order
    # and, on a contact it does NOT call risky, retires the track for every later pair. So the
    # pairs are flattened into one ordered axis and only the first contact per track counts,
    # the same argument as for NC above.
    Tobs = ag.shape[1]
    in_isect_ra = _contains_batch(st64[..., :2], S["polys"], "isc", dev, _pc)
    hits, risks = [], []
    for f in TTC_FUTURE_IDCS:
        t_hi = min(NT, Tobs - f)          # ego step t is compared against observation t+f
        pad = NT - t_hi
        shift = torch.stack([torch.cos(st[..., 2]), torch.sin(st[..., 2])], -1) * (speed * f * DT)[..., None]
        proj = (corn + shift.unsqueeze(-2))[:, :, :t_hi]
        h2 = _sat_any(proj, ag[:, f:f + t_hi], av[:, f:f + t_hi])
        # ego stopped at time_idx -> the CPU skips the pair outright
        h2 = h2 & (speed[:, :, :t_hi] >= STOPPED_SPEED).unsqueeze(-1)
        h2 = h2 & (~rl).view(B, 1, 1, -1)
        rel2 = ag[:, f:f + t_hi].mean(-2).unsqueeze(1) - st[:, :, :t_hi, :2].unsqueeze(3)
        a2 = torch.atan2(rel2[..., 1], rel2[..., 0]) - st[:, :, :t_hi, 2].unsqueeze(-1)
        a2 = torch.atan2(torch.sin(a2), torch.cos(a2)).abs()
        ahead2 = a2 < math.radians(30.0)
        behind2 = a2 > math.radians(150.0)
        area2 = (off_road | multi_lane | in_isect_ra)[:, :, :t_hi].unsqueeze(-1)
        risky = ahead2 | (area2 & ~behind2)
        if pad:
            z = torch.zeros(B, K, pad, h2.shape[-1], dtype=torch.bool, device=dev)
            h2 = torch.cat([h2, z], 2); risky = torch.cat([risky, z], 2)
        hits.append(h2); risks.append(risky)
    H = torch.stack(hits, 3).flatten(2, 3)        # (B,K,T*F,N), ordered as the CPU loops
    R = torch.stack(risks, 3).flatten(2, 3)
    first2 = H & (H.cumsum(2) == 1)
    ttc = (~(first2 & R).any(-1).any(-1)).float()

    cl_xy = torch.as_tensor(np.asarray(S["cl_xy"], np.float32), device=dev)
    cl_pr = torch.as_tensor(np.asarray(S["cl_prog"], np.float32), device=dev)
    cl_ln = torch.as_tensor(np.asarray(S["cl_len"], np.int64), device=dev)
    raw = (_progress(centre[:, :, -1], cl_xy, cl_pr, cl_ln)
           - _progress(centre[:, :, 0], cl_xy, cl_pr, cl_ln)).clamp_min(0)

    # Comfort reads ACCELERATION_X/Y and HEADING straight out of the simulated state array, so
    # it is computed on the CPU next to the simulator and passed in.
    comfort = torch.as_tensor(np.asarray(comfort_cpu, np.float32), device=dev)

    step = torch.zeros_like(speed)
    step[:, :, 1:] = (centre[:, :, 1:] - centre[:, :, :-1]).norm(dim=-1)
    # box centre inside an intersection: DDC and LK (navsim v2) skip those steps
    in_isect_c = _contains_batch(centre_q, S["polys"], "isc", dev, _pc)
    onc = torch.where(oncoming & ~in_isect_c, step, torch.zeros_like(step))
    # the CPU window is oncoming_progress[max(0, t-horizon) : t+1], i.e. t-10 .. t INCLUSIVE,
    # which is 11 samples, not 10.
    H = 11
    cum = torch.cumsum(onc, -1)
    win = cum - torch.cat([torch.zeros(B, K, H, device=dev), cum[:, :, :-H]], -1)
    worst = win.max(-1).values
    ddc = torch.where(worst < 2.0, torch.ones_like(dac),
                      torch.where(worst < 6.0, torch.full_like(dac, 0.5), torch.zeros_like(dac)))

    # navsim v2 PDMScorer._aggregate_pdm_scores: DDC and TLC become multipliers, LK is weighted, and EP is
    # DECOUPLED -- the penalty mask only sets the per-token normaliser, the numerator is
    # the raw progress. pdm_progress plays no part.
    tlc = torch.as_tensor(np.asarray(tlc_cpu, np.float32), device=dev)
    lk = _lane_keeping(centre_q.float(), in_isect_c, cl_xy, cl_ln)
    mult4 = nc * dac * ddc * tlc
    norm = (raw * mult4).amax(1, keepdim=True)
    ep2 = torch.where(norm > PROGRESS_THRESHOLD, (raw / norm.clamp_min(1e-9)).clamp(0.0, 1.0),
                      torch.ones_like(raw))
    out = dict(no_at_fault_collisions=nc, drivable_area_compliance=dac,
               ego_progress=ep2, time_to_collision_within_bound=ttc,
               comfort=comfort, driving_direction_compliance=ddc,
               traffic_light_compliance=tlc, lane_keeping=lk,
               score=mult4 * (5 * ep2 + 5 * ttc + 2 * lk) / 12.0)

    n_steps = NT - 1
    bins = _pose_bins(n_steps, num_pose, dev)
    b_i, k_i, t_i, n_i = pair_hits.nonzero(as_tuple=True)
    keep = t_i > 0                                        # t0 is not attributable
    b_i, k_i, t_i, n_i = (x[keep].tolist() for x in (b_i, k_i, t_i, n_i))
    pose = bins[torch.as_tensor(t_i, dtype=torch.long, device=dev) - 1].tolist() if t_i else []
    ids = aid.cpu().numpy()
    acc = [[{} for _ in range(K)] for _ in range(B)]
    for b, k, n, p in zip(b_i, k_i, n_i, pose):
        acc[b][k].setdefault(int(ids[b, n]), set()).add(p)
    out["pair_gt"] = [[{tid: sorted(v) for tid, v in d.items()} for d in row] for row in acc]
    off = torch.zeros(B, K, num_pose, dtype=torch.long, device=dev)
    off.index_add_(2, bins, off_road[:, :, 1:].long())
    off = (off > 0).cpu().numpy()
    out["twdac_gt"] = [[np.nonzero(off[b, k])[0].tolist() for k in range(K)] for b in range(B)]
    return out
