"""Safety Guardrail (paper Sec. 3.4): a critic that scores the candidate trajectories, and the final selection.

SafetyGuardrail: the K refined plan trajectories (detached) are scored by SWNet layers (SafetyGuardrailDecoder:
global_cross_attn on the shared BEV patch K/V + per-world self_attn with the final agent tokens) with fixed refs and
mode scores and no route cross-attention. The critic query starts from the final plan query; the encoded ego status
is added to the decoder output before the per-candidate PDM sub-score heads (logits). The PwNC and TwDAC heads read
the decoder's final queries (applied in IntentExpert).
select_trajectory: keep the candidates with NC >= 0.92, PwNC >= 0.92, DAC >= 0.1 and TwDAC >= 0.1 (config
thresholds), take the imitation-score argmax among them; a sample without a survivor drops the filter.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from mmengine.config import ConfigDict
from mmcv.cnn.bricks.transformer import TransformerLayerSequence

from navsim.agents.navidrive.modules.blocks import linear_relu_ln, gen_sineembed_for_position
from navsim.agents.navidrive.modules.status_encoder import StatusAttentionEncoder
from navsim.agents.navidrive.modules.swnet import MODELS, build_network  # also registers SWNetLayer


SUB_SCORE_NAMES = (
    "no_at_fault_collisions",
    "drivable_area_compliance",
    "time_to_collision_within_bound",
    "ego_progress",
    "driving_direction_compliance",
    "comfort",
)

# EPDMS sub-scores beyond the PDMS set
EPDMS_EXTRA_NAMES = ("traffic_light_compliance", "lane_keeping")


@MODELS.register_module()
class SafetyGuardrailDecoder(TransformerLayerSequence):
    """Critic decoder: SWNet layers (SWNetLayer) with fixed refs and fixed mode scores (no refinement); the K
    critic queries and the final agent tokens run global_cross_attn / self_attn per world."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        assert "cross_attn" not in self.layers[0].operation_order, (
            "SafetyGuardrailDecoder runs without the dense-BEV value; drop cross_attn from operation_order")

    def forward(self, plan_q, motion_q_w=None, plan_ref=None, mode_ref=None, motion_cls=None,
                patch_value=None, patch_coords=None):
        M = mode_ref.shape[2] // motion_q_w.shape[0]
        for layer in self.layers:
            plan_q, motion_q_w = layer(
                plan_q, motion_q_w,
                plan_ref=plan_ref, mode_ref_w=mode_ref, motion_cls=motion_cls, M=M,
                patch_value=patch_value, patch_coords=patch_coords,
            )
        return plan_q, motion_q_w


class SafetyGuardrail(nn.Module):
    """Builds the SafetyGuardrailDecoder critic + its status encoder + the sub-score, PwNC and TwDAC heads."""

    def __init__(self, config):
        super().__init__()
        self._config = config
        cfg = ConfigDict(config.guardrail_decoder)
        dim = int(cfg["transformerlayers"]["embed_dims"])
        self._dim = dim

        # pair-wise NC head: (candidate, agent, timestep) logit from the critic's final plan + agent queries
        pnc_layers = int(config.guardrail_pwnc_head_num_layers)
        pnc_hidden = int(config.guardrail_pwnc_head_hidden_dim) or dim
        assert pnc_layers >= 1, f"guardrail_pwnc_head_num_layers must be >= 1, got {pnc_layers}"
        _pnc, in_dim = [], dim * 2
        for _ in range(pnc_layers - 1):
            _pnc += [nn.Linear(in_dim, pnc_hidden), nn.ReLU(inplace=True)]
            in_dim = pnc_hidden
        _pnc.append(nn.Linear(in_dim, config.num_pose))
        self.pwnc_head = nn.Sequential(*_pnc)

        # time-wise DAC head: (candidate, timestep) drivable-area logit from the critic's plan query only
        td_layers = int(config.guardrail_twdac_head_num_layers)
        td_hidden = int(config.guardrail_twdac_head_hidden_dim) or dim
        assert td_layers >= 1, f"guardrail_twdac_head_num_layers must be >= 1, got {td_layers}"
        _td, in_dim = [], dim
        for _ in range(td_layers - 1):
            _td += [nn.Linear(in_dim, td_hidden), nn.ReLU(inplace=True)]
            in_dim = td_hidden
        _td.append(nn.Linear(in_dim, config.num_pose))
        self.twdac_head = nn.Sequential(*_td)

        # ego status: velocity (2) + acceleration (2)
        self.status_encoder = StatusAttentionEncoder(4, dim)

        # mode-trajectory embedding added to the agent queries
        self.mode_traj_encoder = nn.Sequential(
            *linear_relu_ln(dim, 1, 1, int(config.num_pose) * 16), nn.Linear(dim, dim))
        self.decoder = build_network(cfg)

        hidden = int(config.guardrail_score_head_hidden_dim)
        self.score_heads = nn.ModuleDict({
            name: nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(), nn.Linear(hidden, 1))
            for name in SUB_SCORE_NAMES + EPDMS_EXTRA_NAMES
        })

    def forward(self, plan_traj, status_feature, patch_value, patch_coords, motion_q_w, mode_ref, motion_cls,
                plan_q_final):
        """plan_traj: [B,K,T,3] metres, detached. motion_q_w, mode_ref, motion_cls: the final SWNet agent tokens,
        mode refs and mode scores; plan_q_final [K,B,D]: the final plan query (the critic query). Returns
        ({name: [B,K] logits}, (the decoder's final plan_q [K,B,D], agent_q [A,K,B,D]))."""
        cfg = self._config
        B, K, T, _ = plan_traj.shape

        # RoPE ref: prepend the origin, normalize to the grid
        gx, gy = cfg.grid_config["x"], cfg.grid_config["y"]
        ref = torch.cat([plan_traj.new_zeros(B, K, 1, 3), plan_traj], dim=2).clone()       # [B,K,T+1,3]
        ref[..., 0] = (ref[..., 0] - gx[0]) / (gx[1] - gx[0])
        ref[..., 1] = (ref[..., 1] - gy[0]) / (gy[1] - gy[0])

        # the final plan query (not detached)
        plan_q = plan_q_final                                                              # [K,B,D]

        # mode refs / scores detached (the agent queries are not); agent query += softmax(mode score)-weighted sum of
        # its M mode-trajectory embeddings (agent-centred metres)
        mr, mcls = mode_ref.detach(), motion_cls.detach()
        rel = mr[..., 1:, :].clone()                                                   # [B,K,AM,T,3]
        rel[..., 0] = (rel[..., 0] - mr[..., 0:1, 0]) * (gx[1] - gx[0])
        rel[..., 1] = (rel[..., 1] - mr[..., 0:1, 1]) * (gy[1] - gy[0])
        mode_emb = self.mode_traj_encoder(
            gen_sineembed_for_position(rel, hidden_dim=16).flatten(-2))                # [B,K,AM,D]
        A = motion_q_w.shape[0]
        M = mode_emb.shape[2] // A
        w = torch.softmax(mcls, dim=-1)                                                # [B,K,A,M]
        rep_emb = torch.einsum("bkam,bkamd->bkad", w, mode_emb.reshape(B, K, A, M, -1))
        motion_q_in = motion_q_w + rep_emb.permute(2, 1, 0, 3)                         # [A,K,B,D]
        out_q, agent_q = self.decoder(
            plan_q, motion_q_w=motion_q_in,
            plan_ref=ref, mode_ref=mr, motion_cls=mcls,
            patch_value=patch_value, patch_coords=patch_coords,
        )                                                                              # [K,B,D], [A,K,B,D]
        # ego status added to the decoder output, right before the heads
        sf = status_feature[:, -1] if status_feature.dim() > 2 else status_feature   # current [velocity(2), accel(2)]
        status_emb = self.status_encoder(sf)
        feat = out_q.permute(1, 0, 2) + status_emb[:, None]                                # [B,K,D]
        logits = {name: head(feat).squeeze(-1) for name, head in self.score_heads.items()}
        return logits, (out_q, agent_q)


def select_trajectory(output, plan_cls, plan_reg_pred, nc_threshold, dac_threshold, pwnc_threshold, twdac_threshold,
                      num_poses, export=False):
    """Inference selection: keep the candidates the critic deems safe (sigmoid NC >= nc_threshold,
    sigmoid DAC >= dac_threshold, prod-composed PwNC >= pwnc_threshold, prod-composed TwDAC >=
    twdac_threshold), then take the imitation-score argmax among them. A sample that keeps no candidate
    drops the filter (argmax over all its candidates). Writes output['trajectory'], ['selection_score'] and
    ['guardrail_fallback'] (no candidate kept). export=True also writes output['candidates']: every candidate's
    trajectory, imitation logit, Guardrail sub-score logits and prod-composed PwNC / TwDAC (tools/reselect_inertial.py)."""
    # imitation score: log sigmoid of the plan-decoder cls of the sample's planning set (argmax picks the first
    # maximum on ties)
    score = F.logsigmoid(plan_cls)                                              # [B,K]
    keep = output["guardrail_no_at_fault_collisions_logits"].sigmoid() >= nc_threshold
    keep &= output["guardrail_drivable_area_compliance_logits"].sigmoid() >= dac_threshold
    # PwNC / TwDAC gate on the PROD-composed value: the thresholds live on the product's scale, NOT a
    # per-timestep probability
    pw = output['guardrail_pwnc_logits'].sigmoid()                              # [B,N,K,T]
    # invalid agent slots are neutral (1.0) -- without this the zero-filled padding slots would drive every
    # product to 0
    pw = pw.masked_fill(~output['agent_valid_mask'][..., None], 1.0)
    pw = pw.prod(dim=-1).prod(dim=1)                                            # [B,K]
    keep &= pw >= pwnc_threshold
    tw = output['guardrail_twdac_logits'].sigmoid().prod(dim=-1)                # [B,K] (no agent dim)
    keep &= tw >= twdac_threshold
    if export:
        cand = {'plan_reg': plan_reg_pred, 'plan_cls': plan_cls, 'pwnc': pw, 'twdac': tw}
        cand.update({f'{name}_logit': output[f'guardrail_{name}_logits'] for name in SUB_SCORE_NAMES + EPDMS_EXTRA_NAMES
                     if f'guardrail_{name}_logits' in output})
        output['candidates'] = {k: v.detach() for k, v in cand.items()}
    # (B,) -- samples where the filter left nothing; they keep every candidate
    fallback = ~keep.any(dim=-1)
    output['guardrail_fallback'] = fallback
    keep = torch.where(fallback[..., None], torch.ones_like(keep), keep)
    score = score.masked_fill(~keep, float('-inf'))

    # the score that is argmax'd (imitation score, -inf on the filtered candidates)
    output['selection_score'] = score

    mode_idx = score.argmax(dim=-1)
    mode_idx = mode_idx[..., None, None, None].repeat(1, 1, num_poses, 3)
    output['trajectory'] = torch.gather(plan_reg_pred, 1, mode_idx).squeeze(1)
