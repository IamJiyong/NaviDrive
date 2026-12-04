"""Dataset classes for the NaviDrive training / caching pipeline.

Provides:
  - CacheOnlyDataset: loads pre-cached features/targets at training time.
  - Dataset: computes features/targets from raw scenes and writes the cache.
"""

from typing import Dict, List, Optional, Tuple
from pathlib import Path
import gc
import logging
import pickle
import gzip
import os

import torch
from tqdm import tqdm

from navsim.common.dataloader import SceneLoader
from navsim.planning.training.abstract_feature_target_builder import (
    AbstractFeatureBuilder,
    AbstractTargetBuilder,
)
from navsim.agents.navidrive.meta_action_labels import attach_meta_action, load_index
from navsim.agents.navidrive.preprocess import preprocess

logger = logging.getLogger(__name__)


def load_feature_target_from_pickle(path: Path) -> Dict[str, torch.Tensor]:
    """Helper function to load pickled feature/target from path."""
    with gzip.open(path, "rb") as f:
        data_dict: Dict[str, torch.Tensor] = pickle.load(f)
    return data_dict


def dump_feature_target_to_pickle(path: Path, data_dict: Dict[str, torch.Tensor]) -> None:
    """Helper function to save feature/target to pickle."""
    # Use compresslevel = 1 to compress the size but also has fast write and read.
    with gzip.open(path, "wb", compresslevel=1) as f:
        pickle.dump(data_dict, f)


def _attach_meta_action(config, token: str, targets) -> None:
    """targets['meta_action'] from the offline meta-action index (meta_action_label_path)."""
    assert config.meta_action_label_path, "meta_action_pred needs meta_action_label_path"
    attach_meta_action(config.meta_action_label_path, token, targets, int(config.meta_action_label_extend_frames))


def _check_meta_action_labels(config, tokens: List[str]) -> None:
    """Training picks the expert by the label: fail before the first step if a training sample has none."""
    labels = load_index(config.meta_action_label_path, int(config.meta_action_label_extend_frames))
    missing = [t for t in tokens if t not in labels]
    if missing:
        raise ValueError(f"{len(missing)} of {len(tokens)} training samples have no meta-action label in "
                         f"{config.meta_action_label_path} (e.g. {missing[:3]}); training with the CFN-Aug samples "
                         f"(extra_cache_paths) needs the label file that covers them")


class CacheOnlyDataset(torch.utils.data.Dataset):
    """Dataset wrapper for feature/target datasets from cache only."""

    def __init__(
        self,
        config,
        cache_path: str,
        feature_builders: List[AbstractFeatureBuilder],
        target_builders: List[AbstractTargetBuilder],
        log_names: Optional[List[str]] = None,
        split: Optional[str] = None,
    ):
        """
        Initializes the dataset module.
        :param cache_path: directory to cache folder
        :param feature_builders: list of feature builders
        :param target_builders: list of target builders
        :param log_names: optional list of log folder to consider, defaults to None
        :param split: "train" / "val" (run_training); with config.extra_cache_train_tokens the listed extra-root samples
            join "train" only
        """
        super().__init__()
        assert Path(cache_path).is_dir(), f"Cache path {cache_path} does not exist!"
        self._cache_path = Path(cache_path)
        expected = [b.get_unique_name() + ".gz" for b in feature_builders + target_builders]

        if log_names is not None:
            self.log_names = [Path(log_name) for log_name in log_names if (self._cache_path / log_name).is_dir()]
        else:
            self.log_names = [log_name for log_name in self._cache_path.iterdir()]

        self._feature_builders = feature_builders
        self._target_builders = target_builders
        self._valid_cache_paths, skipped = self._load_valid_caches(
            cache_path=self._cache_path,
            feature_builders=self._feature_builders,
            target_builders=self._target_builders,
            log_names=self.log_names,
        )
        # extra_cache_paths: more cache roots read alongside cache_path (e.g. a synthetic set), each kept in its own
        # folder; the same log filter applies to each. With extra_cache_train_tokens, the listed samples instead go to
        # the training set whatever their log, and the validation set reads no extra root.
        keep_file = str(getattr(config, "extra_cache_train_tokens", "") or "")
        keep = set(Path(keep_file).read_text().split()) if keep_file else None
        self._extra_tokens = set()
        for extra in [p for p in str(getattr(config, "extra_cache_paths", "") or "").split(",") if p]:
            root = Path(extra)
            assert root.is_dir(), f"Extra cache path {root} does not exist!"
            assert keep is not None, "extra_cache_paths needs extra_cache_train_tokens"
            if split == "val":
                continue
            found, extra_skipped = self._load_valid_caches(
                cache_path=root, feature_builders=self._feature_builders, target_builders=self._target_builders,
                log_names=list(root.iterdir()), tokens=keep)
            skipped += extra_skipped
            logger.info("extra cache %s: %d of the %d listed samples (%s)", root, len(found), len(keep), keep_file)
            self._valid_cache_paths.update(found)
            self._extra_tokens.update(found)
        self.tokens = list(self._valid_cache_paths.keys())
        # a sample is read only if all its files exist; the feature file name carries the SD-map asset hash of
        # sd_map_dir (sd_map_features.sd_map_cache_suffix)
        if skipped:
            logger.warning("%s split: %d cached samples skipped, they lack one of %s", split, skipped, expected)
        if not self.tokens and split != "val":
            raise ValueError(f"no {split} samples in {cache_path} ({skipped} cached samples skipped: they lack one of "
                             f"{expected}; check sd_map_dir and that the cache was built with this config)")
        if split == "train":
            _check_meta_action_labels(config, self.tokens)
        self._config = config
        # Per-sample loading leaves reference cycles that hold the sample's tensors until a full gc;
        # collecting every 64 samples bounds the worker memory. NAVIDRIVE_DATASET_GC_EVERY=0 disables it.
        self._gc_every = int(os.environ.get("NAVIDRIVE_DATASET_GC_EVERY", "64"))
        self._gc_count = 0

    def __len__(self) -> int:
        """
        :return: number of samples to load
        """
        return len(self.tokens)


    def __getitem__(self, idx: int) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        """
        Loads and returns pair of feature and target dict from data.
        :param idx: index of sample to load.
        :return: tuple of feature and target dictionary
        """
        if self._gc_every > 0:
            self._gc_count += 1
            if self._gc_count % self._gc_every == 0:
                gc.collect()
        return self._load_scene_with_token(self.tokens[idx])

    @staticmethod
    def _load_valid_caches(
        cache_path: Path,
        feature_builders: List[AbstractFeatureBuilder],
        target_builders: List[AbstractTargetBuilder],
        log_names: List[Path],
        tokens: Optional[set] = None,
    ) -> Dict[str, Path]:
        """
        Helper method to load valid cache paths.
        :param cache_path: directory of training cache folder
        :param feature_builders: list of feature builders
        :param target_builders: list of target builders
        :param log_names: list of log paths to load
        :param tokens: optional set of tokens to keep (others are skipped without checking their files)
        :return: dictionary of tokens and sample paths as keys / values, number of samples skipped for a missing file
        """

        valid_cache_paths: Dict[str, Path] = {}
        skipped = 0

        for log_name in tqdm(log_names, desc="Loading Valid Caches"):
            log_path = cache_path / log_name
            for token_path in log_path.iterdir():
                if tokens is not None and token_path.name not in tokens:
                    continue
                found_caches: List[bool] = []
                for builder in feature_builders + target_builders:
                    data_dict_path = token_path / (builder.get_unique_name() + ".gz")
                    found_caches.append(data_dict_path.is_file())
                if all(found_caches):
                    valid_cache_paths[token_path.name] = token_path
                else:
                    skipped += 1

        return valid_cache_paths, skipped

    def _load_scene_with_token(self, token: str) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        """
        Helper method to load sample tensors given token
        :param token: unique string identifier of sample
        :return: tuple of feature and target dictionaries
        """

        token_path = self._valid_cache_paths[token]
        
        features: Dict[str, torch.Tensor] = {}
        for builder in self._feature_builders:
            data_dict_path = token_path / (builder.get_unique_name() + ".gz")
            data_dict = load_feature_target_from_pickle(data_dict_path)
            features.update(data_dict)

        targets: Dict[str, torch.Tensor] = {}
        for builder in self._target_builders:
            data_dict_path = token_path / (builder.get_unique_name() + ".gz")
            data_dict = load_feature_target_from_pickle(data_dict_path)
            targets.update(data_dict)

        _attach_meta_action(self._config, token, targets)

        # Apply runtime preprocessing (image loading, calibration, annotation filtering)
        features, targets = preprocess(self._config, features, targets)

        return (features, targets)

class Dataset(torch.utils.data.Dataset):
    """Full dataset that computes features/targets from raw scenes and caches them."""

    def __init__(
        self,
        config,
        scene_loader: SceneLoader,
        feature_builders: List[AbstractFeatureBuilder],
        target_builders: List[AbstractTargetBuilder],
        cache_path: Optional[str] = None,
        force_cache_computation: bool = False,
        return_token: bool = False
    ):
        super().__init__()
        self._scene_loader = scene_loader
        self._feature_builders = feature_builders
        self._target_builders = target_builders

        self._cache_path: Optional[Path] = Path(cache_path) if cache_path else None
        self._force_cache_computation = force_cache_computation
        self._valid_cache_paths: Dict[str, Path] = self._load_valid_caches(
            self._cache_path, feature_builders, target_builders
        )

        self._return_token = return_token
        self._config = config

        if self._cache_path is not None:
            self.cache_dataset()

        
    @staticmethod
    def _load_valid_caches(
        cache_path: Optional[Path],
        feature_builders: List[AbstractFeatureBuilder],
        target_builders: List[AbstractTargetBuilder],
    ) -> Dict[str, Path]:
        """
        Helper method to load valid cache paths.
        :param cache_path: directory of training cache folder
        :param feature_builders: list of feature builders
        :param target_builders: list of target builders
        :return: dictionary of tokens and sample paths as keys / values
        """

        valid_cache_paths: Dict[str, Path] = {}

        if (cache_path is not None) and cache_path.is_dir():
            for log_path in cache_path.iterdir():
                for token_path in log_path.iterdir():
                    found_caches: List[bool] = []
                    for builder in feature_builders + target_builders:
                        data_dict_path = token_path / (builder.get_unique_name() + ".gz")
                        found_caches.append(data_dict_path.is_file())
                    if all(found_caches):
                        valid_cache_paths[token_path.name] = token_path

        return valid_cache_paths

    def _cache_scene_with_token(self, token: str) -> None:
        """
        Helper function to compute feature / targets and save in cache.
        :param token: unique identifier of scene to cache
        """

        scene = self._scene_loader.get_scene_from_token(token, just_img_path=True)
        agent_input = scene.get_agent_input()

        metadata = scene.scene_metadata
        token_path = self._cache_path / metadata.log_name / metadata.initial_token
        os.makedirs(token_path, exist_ok=True)

        for builder in self._feature_builders:
            data_dict_path = token_path / (builder.get_unique_name() + ".gz")
            data_dict = builder.compute_features(agent_input)
            dump_feature_target_to_pickle(data_dict_path, data_dict)

        for builder in self._target_builders:
            data_dict_path = token_path / (builder.get_unique_name() + ".gz")
            data_dict = builder.compute_targets(scene)
            dump_feature_target_to_pickle(data_dict_path, data_dict)

        self._valid_cache_paths[token] = token_path

    def _load_scene_with_token(self, token: str) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        """
        Helper function to load feature / targets from cache.
        :param token:  unique identifier of scene to load
        :return: tuple of feature and target dictionaries
        """

        token_path = self._valid_cache_paths[token]

        features: Dict[str, torch.Tensor] = {}
        for builder in self._feature_builders:
            data_dict_path = token_path / (builder.get_unique_name() + ".gz")
            data_dict = load_feature_target_from_pickle(data_dict_path)
            features.update(data_dict)

        targets: Dict[str, torch.Tensor] = {}
        for builder in self._target_builders:
            data_dict_path = token_path / (builder.get_unique_name() + ".gz")
            data_dict = load_feature_target_from_pickle(data_dict_path)
            targets.update(data_dict)

        return (features, targets)

    def cache_dataset(self) -> None:
        """Caches complete dataset into cache folder."""

        assert self._cache_path is not None, "Dataset did not receive a cache path!"
        os.makedirs(self._cache_path, exist_ok=True)

        # determine tokens to cache
        if self._force_cache_computation:
            tokens_to_cache = self._scene_loader.tokens
        else:
            tokens_to_cache = set(self._scene_loader.tokens) - set(self._valid_cache_paths.keys())
            tokens_to_cache = list(tokens_to_cache)
            logger.info(
                f"""
                Starting caching of {len(tokens_to_cache)} tokens.
                Note: Caching tokens within the training loader is slow. Only use it with a small number of tokens.
                You can cache large numbers of tokens using the `run_dataset_caching.py` python script.
                """
            )

        for token in tqdm(tokens_to_cache, desc="Caching Dataset"):
            self._cache_scene_with_token(token)

    def __len__(self) -> int:
        """
        :return: number of samples to load
        """
        return len(self._scene_loader)

    def __getitem__(self, idx: int) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        """
        Get features or targets either from cache or computed on-the-fly.
        :param idx: index of sample to load.
        :return: tuple of feature and target dictionary
        """

        token = self._scene_loader.tokens[idx]
        features: Dict[str, torch.Tensor] = {}
        targets: Dict[str, torch.Tensor] = {}

        if self._cache_path is not None:
            assert (
                token in self._valid_cache_paths.keys()
            ), f"The token {token} has not been cached yet, please call cache_dataset first!"

            features, targets = self._load_scene_with_token(token)
        else:
            scene = self._scene_loader.get_scene_from_token(self._scene_loader.tokens[idx], just_img_path=True)
            agent_input = scene.get_agent_input()
            for builder in self._feature_builders:
                features.update(builder.compute_features(agent_input))
            
            for builder in self._target_builders:
                targets.update(builder.compute_targets(scene))

        if self._return_token:
            # If return_token is True, we include the token in the output
            features['token'] = token

        # no meta-action label at evaluation: inference does not read it
        features, targets = preprocess(self._config, features, targets)

        return features, targets