"""Unified evaluation entrypoint: stage 1 (Lightning inference) + stage 2 (PDM scoring).

Execution modes:
  - eval_agent.pred_traj_path set  → stage 2 only (PDM scoring)
  - eval_agent.pred_traj_path null → stage 1 (cfg.agent inference with the ckpt_path weights, required) → stage 2
    (cfg.eval_agent PDM scoring)
Every token of the split must have a metric cache and a prediction, and score without error; otherwise the run fails.
metric_cache_path=null with validate_only=true writes the predictions of every token of the split (no scoring).

Stage 1 writes the trajectories the model selected (Safety Guardrail + fallback, built into the model) to
$NAVSIM_EXP_ROOT/<experiment_name>/<test_save_name>.pkl ({token: (num_poses, 3)}); stage 2 scores exactly those.
"""

from pathlib import Path
from typing import Any, Dict, List, Tuple, Union
from dataclasses import asdict
import traceback
import logging
import lzma
import pickle
import os
import uuid

import torch
import torch.distributed as dist
import hydra
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader
import pytorch_lightning as pl
from pytorch_lightning import loggers
import pandas as pd

from navsim.agents.abstract_agent import AbstractAgent
from navsim.common.dataclasses import SensorConfig
from navsim.common.dataloader import SceneLoader, SceneFilter, MetricCacheLoader
from navsim.planning.training.dataset import Dataset
from navsim.planning.training.agent_lightning_module import AgentLightningModule
from navsim.planning.script.run_training import (
    custom_collate_fn,
    _sanitize_dataloader_params,
)
from nuplan.planning.utils.multithreading.worker_utils import worker_map
from navsim.planning.script.builders.worker_pool_builder import build_worker

from navsim.evaluate.pdm_score import pdm_score
from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator
from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PDMScorer
from navsim.planning.metric_caching.metric_cache import MetricCache


logger = logging.getLogger(__name__)

CONFIG_PATH = "config/pdm_scoring"
CONFIG_NAME = "default_run_pdm_score"

EXCLUDE_KEYS = [
    "at_fault_collision_tracked_token",
    "collision_time_idcs",
    "drivable_area_compliance_per_waypoint",
    "collision_tracked_agent_types",
]


# ---------------------------------------------------------------------------
# Stage 1 helpers (Lightning inference)
# ---------------------------------------------------------------------------

def _build_save_name(cfg: DictConfig) -> str:
    """Construct prediction pkl filename from config flags."""
    base = cfg.test_save_name if cfg.test_save_name else "predictions"
    return base + ".pkl"


def _get_stage1_pred_path(cfg: DictConfig) -> str:
    """Prediction pkl path: $NAVSIM_EXP_ROOT/<experiment_name>/<save name> (cfg.output_dir), written by the agent's
    callback at the end of stage 1 and read by stage 2."""
    return os.path.join(cfg.output_dir, _build_save_name(cfg))


def _build_inference_dataloader(cfg: DictConfig, agent: AbstractAgent) -> DataLoader:
    """Build DataLoader for inference (saves test trajectories).

    Uses full SceneLoader with sensor blobs. If cfg.cache_path is set,
    Dataset will load precomputed features from cache (fast path).
    """
    scene_loader = SceneLoader(
        sensor_blobs_path=None,
        data_path=Path(cfg.navsim_log_path),
        scene_filter=instantiate(cfg.train_test_split.scene_filter),
        sensor_config=SensorConfig.build_no_sensors(),
    )
    # metric_cache_path null (prediction only, e.g. for the NAVSIM v2 EPDMS scorer): every token of the split
    cache_tokens = None
    if cfg.metric_cache_path is not None:
        cache_tokens = set(MetricCacheLoader(Path(cfg.metric_cache_path)).tokens)
        _check_metric_cache(set(scene_loader.tokens), cache_tokens, cfg.metric_cache_path)

    log_files_all = []
    tokens_all = []
    for log_file, tokens_list in scene_loader.get_tokens_list_per_log().items():
        log_files_all.append(log_file)
        tokens_all.extend(tokens_list)

    scene_filter = instantiate(cfg.train_test_split.scene_filter)
    scene_filter.log_names = log_files_all
    scene_filter.tokens = tokens_all if cache_tokens is None else list(set(tokens_all) & cache_tokens)

    scene_loader_inference = SceneLoader(
        sensor_blobs_path=Path(cfg.sensor_blobs_path),
        data_path=Path(cfg.navsim_log_path),
        scene_filter=scene_filter,
        sensor_config=agent.get_sensor_config(),
    )
    dataset = Dataset(
        config=cfg.agent.config,
        scene_loader=scene_loader_inference,
        feature_builders=agent.get_feature_builders(),
        target_builders=agent.get_target_builders(),
        cache_path=cfg.cache_path,
        force_cache_computation=cfg.force_cache_computation,
        return_token=True,
    )
    dataloader_params = _sanitize_dataloader_params(cfg.dataloader.params)
    return DataLoader(
        dataset, **dataloader_params, shuffle=False, collate_fn=custom_collate_fn
    )


def _check_metric_cache(scene_tokens: set, cache_tokens: set, metric_cache_path: str) -> None:
    """Every token of the split needs a metric cache: a missing one would silently drop the token from the score."""
    missing = scene_tokens - cache_tokens
    unused = cache_tokens - scene_tokens
    logger.info("Tokens: %d in the split, %d with a metric cache, %d metric caches not in the split",
                len(scene_tokens), len(scene_tokens & cache_tokens), len(unused))
    if missing:
        raise RuntimeError(f"{len(missing)} of {len(scene_tokens)} tokens have no metric cache in {metric_cache_path} "
                           f"(e.g. {sorted(missing)[:5]}); build it with run_metric_caching.py for this split")


def _load_checkpoint(cfg: DictConfig, lightning_module: AgentLightningModule) -> None:
    """Load the trained weights into the module (strict). Accepts a full Lightning checkpoint or a state-dict-only
    file {"state_dict": {"agent.<param>": tensor}}; only "state_dict" is read."""
    ckpt_path = cfg.ckpt_path
    logger.info("Loading checkpoint: %s", ckpt_path)
    state_dict = torch.load(ckpt_path, map_location="cpu")["state_dict"]
    lightning_module.load_state_dict(state_dict, strict=True)


def _build_trainer(cfg: DictConfig, agent: AbstractAgent) -> pl.Trainer:
    """Build Trainer for stage 1 inference."""
    tb_logger = loggers.TensorBoardLogger(
        save_dir=cfg.output_dir, name="lightning_logs_test", version=""
    )

    trainer_params = OmegaConf.to_container(cfg.trainer.params, resolve=True)
    strategy = trainer_params.pop("strategy", "ddp")

    return pl.Trainer(
        **trainer_params,
        strategy=strategy,
        logger=tb_logger,
        callbacks=agent.get_training_callbacks(),
    )


# ---------------------------------------------------------------------------
# Stage 2 helpers (PDM scoring)
# ---------------------------------------------------------------------------

def run_pdm_score_worker(args: List[Dict[str, Union[List[str], DictConfig]]]) -> List[Dict[str, Any]]:
    """Worker function that runs PDM scoring for a subset of scenes.
    Distributed across workers via worker_map.
    """
    node_id = int(os.environ.get("NODE_RANK", 0))
    thread_id = str(uuid.uuid4())
    logger.info(f"Starting worker in thread_id={thread_id}, node_id={node_id}")

    log_names = [a["log_file"] for a in args]
    tokens = [t for a in args for t in a["tokens"]]
    cfg: DictConfig = args[0]["cfg"]

    simulator: PDMSimulator = instantiate(cfg.simulator)
    scorer: PDMScorer = instantiate(cfg.scorer)
    assert (
        simulator.proposal_sampling == scorer.proposal_sampling
    ), "Simulator and scorer proposal sampling has to be identical"
    agent: AbstractAgent = instantiate(cfg.eval_agent)
    agent.initialize()

    metric_cache_loader = MetricCacheLoader(Path(cfg.metric_cache_path))
    scene_filter: SceneFilter = instantiate(cfg.train_test_split.scene_filter)
    scene_filter.log_names = log_names
    scene_filter.tokens = tokens
    scene_loader = SceneLoader(
        sensor_blobs_path=Path(cfg.sensor_blobs_path),
        data_path=Path(cfg.navsim_log_path),
        scene_filter=scene_filter,
        sensor_config=agent.get_sensor_config(),
    )

    tokens_to_evaluate = list(set(scene_loader.tokens) & set(metric_cache_loader.tokens))
    pdm_results: List[Dict[str, Any]] = []
    for idx, token in enumerate(tokens_to_evaluate):
        logger.info(
            f"Processing scenario {idx + 1} / {len(tokens_to_evaluate)} in thread_id={thread_id}, node_id={node_id}"
        )
        score_row: Dict[str, Any] = {"token": token, "valid": True}
        try:
            metric_cache_path = metric_cache_loader.metric_cache_paths[token]
            with lzma.open(metric_cache_path, "rb") as f:
                metric_cache: MetricCache = pickle.load(f)

            agent_input = scene_loader.get_agent_input_from_token(token)
            # the eval agent (LoadTrajectoryAgent) looks the prediction up by the scene's current token
            scene = scene_loader.get_scene_from_token(token)
            trajectory = agent.compute_trajectory(agent_input, scene)

            pdm_result = pdm_score(
                metric_cache=metric_cache,
                model_trajectory=trajectory,
                future_sampling=simulator.proposal_sampling,
                simulator=simulator,
                scorer=scorer,
            )
            score_row.update(asdict(pdm_result))
        except Exception:
            logger.warning(f"----------- Agent failed for token {token}:")
            traceback.print_exc()
            score_row["valid"] = False

        pdm_results.append(score_row)
    return pdm_results


def _load_scenes_and_metrics(cfg: DictConfig) -> Tuple[SceneLoader, MetricCacheLoader]:
    """Initialize scene loader and metric cache loader, log token intersection info."""
    scene_loader = SceneLoader(
        sensor_blobs_path=None,
        data_path=Path(cfg.navsim_log_path),
        scene_filter=instantiate(cfg.train_test_split.scene_filter),
        sensor_config=SensorConfig.build_no_sensors(),
    )
    metric_cache_loader = MetricCacheLoader(Path(cfg.metric_cache_path))

    _check_metric_cache(set(scene_loader.tokens), set(metric_cache_loader.tokens), cfg.metric_cache_path)
    logger.info("Starting pdm scoring of %s scenarios...", str(len(scene_loader.tokens)))

    return scene_loader, metric_cache_loader


def _check_predictions(cfg: DictConfig, tokens: List[str]) -> None:
    """Every token of the split needs a predicted trajectory (stage 1 output)."""
    pred_path = cfg.eval_agent.pred_traj_path
    with open(pred_path, "rb") as f:
        predicted = set(pickle.load(f))
    missing = set(tokens) - predicted
    logger.info("Predictions: %d tokens in %s, %d tokens to score, %d without a prediction",
                len(predicted), pred_path, len(tokens), len(missing))
    if missing:
        raise RuntimeError(f"{len(missing)} of {len(tokens)} tokens have no prediction in {pred_path} "
                           f"(e.g. {sorted(missing)[:5]})")


def _build_data_points(
    cfg: DictConfig, scene_loader: SceneLoader
) -> Tuple[List[Dict], List[str], List[str]]:
    """Build worker data points from scene loader's per-log token lists."""
    data_points = []
    log_files_all = []
    tokens_all = []
    for log_file, tokens_list in scene_loader.get_tokens_list_per_log().items():
        data_points.append({"cfg": cfg, "log_file": log_file, "tokens": tokens_list})
        log_files_all.append(log_file)
        tokens_all.extend(tokens_list)
    return data_points, log_files_all, tokens_all


def _resolve_csv_filename(cfg: DictConfig) -> str:
    """Determine the output CSV filename based on eval_agent's pred_traj_path."""
    pred_path = cfg.eval_agent.get("pred_traj_path", None)
    if pred_path and pred_path != "predictions.pkl":
        return cfg.save_csv or Path(pred_path).stem.replace("predictions", "result") + ".csv"
    return cfg.save_csv or "result.csv"


def _aggregate_and_save_results(
    score_rows: List[Dict[str, Any]], output_dir: str, csv_filename: str
) -> None:
    """Aggregate PDM score rows, compute averages, and save to CSV."""
    pdm_score_df = pd.DataFrame(score_rows)
    num_successful = pdm_score_df["valid"].sum()
    num_failed = len(pdm_score_df) - num_successful

    columns_to_exclude = ["token", "valid"] + EXCLUDE_KEYS
    columns_to_exclude = [col for col in columns_to_exclude if col in pdm_score_df.columns]

    average_row = pdm_score_df.drop(columns=columns_to_exclude).mean(skipna=True)
    average_row["token"] = "average"
    average_row["valid"] = pdm_score_df["valid"].all()
    pdm_score_df.loc[len(pdm_score_df)] = average_row

    save_path = Path(output_dir)
    pdm_score_df.to_csv(save_path / csv_filename)

    logger.info(
        "Finished running evaluation.\n"
        "    Number of successful scenarios: %d.\n"
        "    Number of failed scenarios: %d.\n"
        "    Final average score: %.4f.\n"
        "    Results saved to: %s.",
        num_successful,
        num_failed,
        pdm_score_df["score"].mean(),
        save_path / csv_filename,
    )
    if num_failed:
        raise RuntimeError(f"PDM scoring failed for {num_failed} of {len(score_rows)} tokens (tracebacks above, "
                           f"column 'valid' of {save_path / csv_filename}); the average covers the others only")


# ---------------------------------------------------------------------------
# Main entrypoint
# ---------------------------------------------------------------------------

@hydra.main(config_path=CONFIG_PATH, config_name=CONFIG_NAME, version_base=None)
def main(cfg: DictConfig) -> None:
    """Main entrypoint for evaluation.

    - eval_agent.pred_traj_path set  -> stage 2 only (PDM scoring)
    - eval_agent.pred_traj_path null -> stage 1 (cfg.agent inference) -> stage 2 (cfg.eval_agent PDM scoring)
    """
    pl.seed_everything(cfg.seed, workers=True)
    logger.info("Output dir: %s", cfg.output_dir)

    needs_inference = cfg.eval_agent.get("pred_traj_path", None) is None
    if cfg.metric_cache_path is None and not (needs_inference and cfg.validate_only):
        raise ValueError("PDM scoring (stage 2) needs metric_cache_path; with metric_cache_path=null set "
                         "validate_only=true to only write the predictions")

    if needs_inference:
        # ── Stage 1: Lightning inference ──────────────────────────────────
        logger.info("Stage 1: Running Lightning inference to save predictions")
        if not cfg.ckpt_path:
            raise ValueError("stage 1 needs the trained weights: ckpt_path=<checkpoint> (or score saved predictions "
                             "with eval_agent.pred_traj_path=<predictions.pkl>)")
        # the checkpoint overwrites every weight: do not download the pretrained image backbone
        cfg.agent.config.image_backbone_pretrained = False
        if cfg.candidates_save_name:
            cfg.agent.config.export_candidates = True
        stage1_agent: AbstractAgent = instantiate(cfg.agent)

        lightning_module = AgentLightningModule(agent=stage1_agent)
        trainer = _build_trainer(cfg, stage1_agent)
        val_dataloader = _build_inference_dataloader(cfg, stage1_agent)

        _load_checkpoint(cfg, lightning_module)
        lightning_module.prediction_save_path = _get_stage1_pred_path(cfg)
        if cfg.candidates_save_name:
            lightning_module.candidates_save_path = str(Path(cfg.output_dir) / f"{cfg.candidates_save_name}.pkl")

        trainer.validate(model=lightning_module, dataloaders=val_dataloader)

        if cfg.validate_only:
            logger.info("validate_only=true: skipping PDM scoring")
            return

        # Non-rank-0 processes exit after stage 1 (DDP)
        if dist.is_initialized() and dist.get_rank() != 0:
            return

        # Inject pred_traj_path into eval_agent for stage 2
        pred_path = _get_stage1_pred_path(cfg)
        logger.info("Stage 1 predictions saved to: %s", pred_path)
        OmegaConf.update(cfg, "eval_agent.pred_traj_path", pred_path)

    # ── Stage 2: PDM scoring ───────────────────────────────────────────────
    logger.info("Stage 2: Running PDM scoring")
    worker = build_worker(cfg)
    scene_loader, metric_cache_loader = _load_scenes_and_metrics(cfg)
    data_points, log_files_all, tokens_all = _build_data_points(cfg, scene_loader)
    _check_predictions(cfg, tokens_all)
    csv_filename = _resolve_csv_filename(cfg)

    score_rows = worker_map(worker, run_pdm_score_worker, data_points)
    _aggregate_and_save_results(score_rows, cfg.output_dir, csv_filename)


if __name__ == "__main__":
    main()
