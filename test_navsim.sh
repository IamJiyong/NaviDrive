#!/bin/bash
# =============================================================================
#  NaviDrive - Evaluation on NAVSIM navtest
#
#    stage 1 : run_evaluation.py                 navtest forward pass -> candidates.pkl (candidate trajectories
#                                                with their Safety Guardrail scores)
#    stage 2 : tools/reselect_inertial.py        NAVSIM scoring setting below -> predictions_navsim.pkl
#    stage 3 : navsim_v2 run_pdm_score_one_stage  EPDMS of predictions_navsim.pkl (official NAVSIM v2 scorer,
#                                                one stage, non-reactive)
#
#  Stage 1 reads the images directly (no feature cache) and needs only the annotations of the release. Stages 2
#  and 3 need the navtest metric cache of cache.sh (step 3).
# =============================================================================
set -e

BASE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$BASE"


# ---- environment ------------------------------------------------------------
export OPENSCENE_DATA_ROOT=$(realpath -m "${OPENSCENE_DATA_ROOT:-$BASE/dataset}")   # NAVSIM data + the NaviDrive release
export NAVSIM_EXP_ROOT=$(realpath -m "${NAVSIM_EXP_ROOT:-$BASE/exp}")               # caches and outputs
export NUPLAN_MAPS_ROOT=$OPENSCENE_DATA_ROOT/maps
export NUPLAN_MAP_VERSION=nuplan-maps-v1.0
export HYDRA_FULL_ERROR=1
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
export OMP_NUM_THREADS=8


# ---- configuration ----------------------------------------------------------
CKPT=${CKPT:-$BASE/ckpts/navidrive_15ep.ckpt}
NGPU=1                                  # GPUs for stage 1
BATCH=4                                 # samples per GPU, stage 1
WORKERS=16                              # CPU processes, stage 2
THREADS=32                              # CPU workers (ray), stage 3
EXPERIMENT=evaluation/navidrive_navtest # predictions and scores -> $NAVSIM_EXP_ROOT/$EXPERIMENT
NAVTEST_METRIC_CACHE=$NAVSIM_EXP_ROOT/metric_cache_v2/navtest

# The model's selection (stage 1; the agent config defaults):
SELECTION=(
    ++agent.config.intent_expert_confidence_threshold=0.7   # generalist expert when the meta-action confidence < 0.7
    ++agent.config.guardrail_nc_threshold=0.92              # keep candidates with NC >= 0.92 ...
    ++agent.config.guardrail_pwnc_threshold=0.92            # ... pair-wise NC >= 0.92 ...
    ++agent.config.guardrail_dac_threshold=0.1              # ... DAC >= 0.1 ...
    ++agent.config.guardrail_twdac_threshold=0.1            # ... time-wise DAC >= 0.1, then the best imitation score
)

# NAVSIM scoring setting (stage 2) of the released checkpoint:
WEIGHTS=imi=2.5,NC=165,DAC=67.5,DDC=13,TLC=1.5,PwNC=2.5,TwDAC=1,TTC=0,EP=9.5,C=0,LK=0.5
INERT=0.5
FILTER=0.92,0.92,0.1,0.1

OUT=$NAVSIM_EXP_ROOT/$EXPERIMENT
[ -s "$CKPT" ] || { echo "checkpoint not found: $CKPT (README, Checkpoint)"; exit 1; }


# ---- stage 1 : navtest predictions and candidates ---------------------------
PYTHONPATH=$BASE NAVSIM_DEVKIT_ROOT=$BASE \
python navsim/planning/script/run_evaluation.py \
    agent=navidrive \
    train_test_split=navtest \
    experiment_name=$EXPERIMENT \
    "ckpt_path='$CKPT'" \
    metric_cache_path=null \
    cache_path=null \
    validate_only=true \
    test_save_name=predictions \
    candidates_save_name=candidates \
    +trainer.params.devices=$NGPU \
    dataloader.params.batch_size=$BATCH \
    dataloader.params.num_workers=8 \
    "${SELECTION[@]}"


# ---- stage 2 : NAVSIM scoring -----------------------------------------------
(
    cd $BASE/navsim_v2
    PYTHONPATH=$BASE/navsim_v2 NAVSIM_DEVKIT_ROOT=$BASE/navsim_v2 OMP_NUM_THREADS=1 \
    python $BASE/tools/reselect_inertial.py \
        --candidates $OUT/candidates.pkl \
        --metric-cache $NAVTEST_METRIC_CACHE \
        --out $OUT/predictions_navsim.pkl \
        --weights $WEIGHTS,INERT=$INERT \
        --filter $FILTER \
        --workers $WORKERS
)


# ---- stage 3 : EPDMS (NAVSIM v2) --------------------------------------------
(
    cd $BASE/navsim_v2
    PYTHONPATH=$BASE/navsim_v2 NAVSIM_DEVKIT_ROOT=$BASE/navsim_v2 \
    python navsim/planning/script/run_pdm_score_one_stage.py \
        train_test_split=navtest \
        agent=load_traj_agent \
        "agent.pred_traj_path='$OUT/predictions_navsim.pkl'" \
        traffic_agents=non_reactive \
        metric_cache_path=$NAVTEST_METRIC_CACHE \
        experiment_name=$EXPERIMENT/epdms \
        worker=ray_distributed_no_torch \
        worker.threads_per_node=$THREADS
)

CSV=$(find $OUT/epdms -name '*.csv' ! -path '*/code/*' | sort | tail -1)
python - "$CSV" <<'PY'
import sys
import pandas as pd
df = pd.read_csv(sys.argv[1])
frames = df[df["token"] != "average_all_frames"]
# the scorer only warns about tokens without a metric cache: a partial cache would give a partial average
assert len(frames) == 12146 and frames["valid"].all(), f"{len(frames)} scored frames, {int((~frames['valid']).sum())} invalid"
row = df.set_index("token").loc["average_all_frames"]
cols = [("NC", "no_at_fault_collisions"), ("DAC", "drivable_area_compliance"), ("DDC", "driving_direction_compliance"),
        ("TLC", "traffic_light_compliance"), ("EP", "ego_progress"), ("TTC", "time_to_collision_within_bound"),
        ("LK", "lane_keeping"), ("HC", "history_comfort"), ("EC", "two_frame_extended_comfort"), ("EPDMS", "score")]
print("  ".join(f"{name} {100 * float(row[col]):.2f}" for name, col in cols))
print("scores ->", sys.argv[1])
PY
