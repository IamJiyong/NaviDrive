from typing import Dict
from pathlib import Path
import logging
import os

try:
    import resource
except ImportError:  # pragma: no cover - unavailable on Windows
    resource = None

import hydra
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader
import pytorch_lightning as pl
from pytorch_lightning import loggers
from pytorch_lightning.strategies import DDPStrategy
from pytorch_lightning.callbacks import ModelCheckpoint

import torch
import collections
import collections.abc

from navsim.agents.abstract_agent import AbstractAgent
from navsim.planning.training.dataset import CacheOnlyDataset
from navsim.planning.training.agent_lightning_module import AgentLightningModule


logger = logging.getLogger(__name__)

CONFIG_PATH = "config/training"
CONFIG_NAME = "default_training"


def _raise_dataloader_nofile_limit() -> None:
    """Give multi-worker loaders enough file descriptors to transfer tensor storage."""
    if resource is None:
        return

    soft_limit, hard_limit = resource.getrlimit(resource.RLIMIT_NOFILE)
    if hard_limit > soft_limit:
        resource.setrlimit(resource.RLIMIT_NOFILE, (hard_limit, hard_limit))
        logger.info(
            "Raised RLIMIT_NOFILE soft limit from %d to %d for DataLoader workers",
            soft_limit,
            hard_limit,
        )


def _sanitize_dataloader_params(dataloader_params: DictConfig) -> Dict:
    """Build DataLoader kwargs safely for both multi-worker and single-worker modes."""
    params = dict(dataloader_params)
    num_workers = int(params.get("num_workers", 0) or 0)

    # PyTorch forbids prefetch/persistent_workers when num_workers == 0.
    if num_workers == 0:
        if "prefetch_factor" in params:
            params.pop("prefetch_factor", None)
            logger.info("Removed dataloader.prefetch_factor because num_workers=0")
        if "persistent_workers" in params:
            params.pop("persistent_workers", None)
            logger.info("Removed dataloader.persistent_workers because num_workers=0")
        if "timeout" in params:
            params.pop("timeout", None)
            logger.info("Removed dataloader.timeout because num_workers=0")
    else:
        _raise_dataloader_nofile_limit()
        # Keep workers alive across epochs to avoid end-of-epoch teardown/restart stalls.
        if "persistent_workers" not in params:
            params["persistent_workers"] = True
            logger.info("Set dataloader.persistent_workers=True because num_workers>0")
        # Avoid indefinite hang when a worker is stuck on I/O/decode.
        timeout = int(params.get("timeout", 0) or 0)
        default_timeout = int(os.environ.get("DATALOADER_TIMEOUT_SECONDS", "180"))
        if timeout <= 0 and default_timeout > 0:
            params["timeout"] = default_timeout
            logger.info("Set dataloader.timeout=%d sec because num_workers>0", default_timeout)

    return params


def custom_collate_fn(batch):
    elem = batch[0]

    # Path (the cached lidar paths; the camera-only model never reads the point clouds): kept as a list
    if isinstance(elem, Path):
        return list(batch)

    # Tensor: stacked when the shapes match, else kept as a list
    if isinstance(elem, torch.Tensor):
        try:
            return torch.stack(batch, dim=0)
        except RuntimeError:
            return batch

    # Mapping: only the keys present in every sample (some targets are conditional)
    elif isinstance(elem, collections.abc.Mapping):
        keys = [k for k in elem if all(k in d for d in batch)]
        return {
            key: custom_collate_fn([d[key] for d in batch]) for key in keys
        }

    # NamedTuple: field-wise
    elif isinstance(elem, tuple) and hasattr(elem, "_fields"):
        return type(elem)(*(custom_collate_fn(samples) for samples in zip(*batch)))

    # tuple: element-wise
    elif isinstance(elem, tuple):
        return tuple(custom_collate_fn(samples) for samples in zip(*batch))

    # Sequence: element-wise when the lengths match, else kept as a list
    elif isinstance(elem, collections.abc.Sequence) and not isinstance(elem, (str, bytes)):
        it = iter(batch)
        length = len(next(it))
        if not all(len(x) == length for x in it):
            return batch
        transposed = zip(*batch)
        return [custom_collate_fn(samples) for samples in transposed]

    # anything else (numbers, strings): kept as a list
    else:
        return batch


@hydra.main(config_path=CONFIG_PATH, config_name=CONFIG_NAME, version_base=None)
def main(cfg: DictConfig) -> None:
    """Main entrypoint for training an agent."""
    pl.seed_everything(cfg.seed, workers=True)
    logger.info("Global Seed set to %d", cfg.seed)
    logger.info("Output dir: %s", cfg.output_dir)
    # NaviDriveAgent skips a step with non-finite predictions through a NaN loss, which only the fp16 GradScaler drops
    if cfg.trainer.params.precision != "16-mixed":
        raise ValueError(f"trainer.params.precision must be 16-mixed, got {cfg.trainer.params.precision}")

    logger.info("Building Agent")
    agent: AbstractAgent = instantiate(cfg.agent)

    logger.info("Building Lightning Module")
    lightning_module = AgentLightningModule(agent=agent)

    # --- Datasets: training reads the features / targets cached by run_dataset_caching.py ---
    assert cfg.use_cache_without_dataset, \
        "training reads the dataset cache only (use_cache_without_dataset=true; build it with run_dataset_caching.py)"
    logger.info("Using cached data without building SceneLoader")
    assert not cfg.force_cache_computation, \
        "force_cache_computation must be False when using cached data without building SceneLoader"
    assert cfg.cache_path is not None, \
        "cache_path must be provided when using cached data without building SceneLoader"
    train_data = CacheOnlyDataset(
        config=cfg.agent.config,
        cache_path=cfg.cache_path,
        feature_builders=agent.get_feature_builders(),
        target_builders=agent.get_target_builders(),
        log_names=cfg.train_logs,
        split="train",
    )
    val_data = CacheOnlyDataset(
        config=cfg.agent.config,
        cache_path=cfg.cache_path,
        feature_builders=agent.get_feature_builders(),
        target_builders=agent.get_target_builders(),
        log_names=cfg.val_logs,
        split="val",
    )

    # --- Dataloaders ---
    dataloader_params = _sanitize_dataloader_params(cfg.dataloader.params)
    logger.info("DL params: %s", dataloader_params)

    train_dataloader = DataLoader(train_data, **dataloader_params, shuffle=True, collate_fn=custom_collate_fn)
    val_dataloader = DataLoader(val_data, **dataloader_params, shuffle=False, collate_fn=custom_collate_fn)
    logger.info("Num training samples: %d", len(train_data))
    logger.info("Num validation samples: %d", len(val_data))

    # --- Trainer ---
    tb_logger = loggers.TensorBoardLogger(save_dir=cfg.output_dir, name="lightning_logs", version="")

    trainer_params = OmegaConf.to_container(cfg.trainer.params, resolve=True)
    strategy = trainer_params.pop("strategy", "ddp")
    if strategy == "ddp" and cfg.ddp_find_unused_parameters:
        strategy = DDPStrategy(find_unused_parameters=True)

    sync_batchnorm = bool(cfg.syncbn)

    checkpoint_dirpath = cfg.output_dir + "/lightning_logs/checkpoints/"
    checkpoint_callback = ModelCheckpoint(
        dirpath=checkpoint_dirpath,
        filename="{epoch}-{step}",
        save_top_k=-1,
        save_on_train_epoch_end=True,
        every_n_epochs=cfg.every_n_epochs,
        save_last=True,
        enable_version_counter=False,   # a resumed run overwrites last.ckpt instead of writing last-v1.ckpt
    )
    training_callbacks = agent.get_training_callbacks()
    training_callbacks.append(checkpoint_callback)

    trainer = pl.Trainer(
        **trainer_params,
        strategy=strategy,
        logger=tb_logger,
        callbacks=training_callbacks,
        sync_batchnorm=sync_batchnorm,
    )
    if sync_batchnorm:
        logger.info("SyncBatchNorm enabled")

    # --- Fit ---
    logger.info("Starting Training")
    fit_kwargs = dict(
        model=lightning_module,
        train_dataloaders=train_dataloader,
        val_dataloaders=val_dataloader,
    )
    if cfg.resume_from is not None:
        logger.info("Resuming the training state from %s", cfg.resume_from)
        fit_kwargs["ckpt_path"] = cfg.resume_from
    trainer.fit(**fit_kwargs)


if __name__ == "__main__":
    main()
