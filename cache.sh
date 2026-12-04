#!/bin/bash
# =============================================================================
#  NaviDrive - Preprocessing
#
#    step 1 : navtrain feature cache   NAVSIM navtrain -> features / targets for training
#    step 2 : CFN Aug feature cache    the released CFN Aug samples -> features / targets for training
#    step 3 : navtest metric cache     NAVSIM v2 metric cache for the EPDMS of test_navsim.sh
#
#  Run once after downloading the data (docs/install.md). Steps 1 and 2 are needed to train, step 3 only to
#  evaluate: `STEPS=3 bash cache.sh` runs step 3 alone. The feature caches hold image paths, not images, so they are
#  small and need no GPU.
# =============================================================================
set -e

BASE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$BASE"


# ---- environment ------------------------------------------------------------
export OPENSCENE_DATA_ROOT=$(realpath -m "${OPENSCENE_DATA_ROOT:-$BASE/dataset}")   # NAVSIM data + the NaviDrive release
export NAVSIM_EXP_ROOT=$(realpath -m "${NAVSIM_EXP_ROOT:-$BASE/exp}")               # caches and outputs
export NUPLAN_MAPS_ROOT=$OPENSCENE_DATA_ROOT/maps
export NUPLAN_MAP_VERSION=nuplan-maps-v1.0
export NAVSIM_DEVKIT_ROOT=$BASE
export PYTHONPATH=$BASE
export HYDRA_FULL_ERROR=1
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python


# ---- configuration ----------------------------------------------------------
STEPS=${STEPS:-1,2,3}                             # steps to run; evaluation only needs STEPS=3
WORKERS=${WORKERS:-32}                            # CPU workers (ray) for every step

NAVTRAIN_CACHE=$NAVSIM_EXP_ROOT/cache/navtrain
CFN_AUG_CACHE=$NAVSIM_EXP_ROOT/cache/cfn_aug
NAVTEST_METRIC_CACHE=$NAVSIM_EXP_ROOT/metric_cache_v2/navtest


# ---- step 1 : navtrain feature cache ----------------------------------------
if [[ ",$STEPS," == *",1,"* ]]; then
python navsim/planning/script/run_dataset_caching.py \
    agent=navidrive \
    train_test_split=navtrain \
    experiment_name=caching/navtrain \
    cache_path=$NAVTRAIN_CACHE \
    worker=ray_distributed_no_torch \
    worker.threads_per_node=$WORKERS
fi


# ---- step 2 : CFN Aug feature cache -----------------------------------------
# The CFN Aug logs hold several synthetic samples per log, so the samples are selected by token: the split config
# (scene filter = the released token list) is written outside the repository and found through hydra.searchpath.
# Its name, cfn_aug, picks annotations/route_index/cfn_aug.npz as the route index.
if [[ ",$STEPS," == *",2,"* ]]; then
HC=$NAVSIM_EXP_ROOT/hydra_cfg
mkdir -p $HC/train_test_split/scene_filter
python - "$OPENSCENE_DATA_ROOT/annotations/cfn_aug_train_tokens.txt" "$HC/train_test_split" <<'PY'
import sys
from pathlib import Path
tokens = Path(sys.argv[1]).read_text().split()
out = Path(sys.argv[2])
lines = ["_target_: navsim.common.dataclasses.SceneFilter", "_convert_: all", "num_history_frames: 4",
         "num_future_frames: 10", "frame_interval: 1", "has_route: true", "max_scenes: null", "log_names: null",
         "tokens:"] + [f"- '{t}'" for t in tokens]
(out / "scene_filter" / "cfn_aug.yaml").write_text("\n".join(lines) + "\n")
(out / "cfn_aug.yaml").write_text("defaults:\n  - scene_filter: cfn_aug\n\ndata_split: synthetic_laneshift_v10\n"
                                  "name: cfn_aug\n")
print(f"cfn_aug split: {len(tokens)} tokens")
PY
python navsim/planning/script/run_dataset_caching.py \
    "hydra.searchpath=[pkg://navsim.planning.script.config.common,file://$HC]" \
    agent=navidrive \
    train_test_split=cfn_aug \
    experiment_name=caching/cfn_aug \
    cache_path=$CFN_AUG_CACHE \
    worker=ray_distributed_no_torch \
    worker.threads_per_node=$WORKERS
fi


# ---- step 3 : navtest metric cache (NAVSIM v2) ------------------------------
# EPDMS is scored by the official NAVSIM v2 code in navsim_v2/, which has its own metric cache format.
if [[ ",$STEPS," == *",3,"* ]]; then
(
    cd $BASE/navsim_v2
    PYTHONPATH=$BASE/navsim_v2 NAVSIM_DEVKIT_ROOT=$BASE/navsim_v2 \
    python navsim/planning/script/run_metric_caching.py \
        train_test_split=navtest \
        metric_cache_path=$NAVTEST_METRIC_CACHE \
        worker=ray_distributed_no_torch \
        worker.threads_per_node=$WORKERS
)
fi


echo "done (steps $STEPS)"
echo "  navtrain feature cache -> $NAVTRAIN_CACHE"
echo "  CFN Aug feature cache  -> $CFN_AUG_CACHE"
echo "  navtest metric cache   -> $NAVTEST_METRIC_CACHE"
