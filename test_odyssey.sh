#!/bin/bash
# =============================================================================
#  NaviDrive - Closed-loop evaluation on Odyssey (the main benchmark)
#
#    MODE=check : config, model build and a 20-step audited rollout (1 GPU)
#    MODE=debug : three scenes, short (1 GPU)
#    MODE=full  : the benchmark, 100 scenes x {non-reactive, reactive}
#
#  Needs an Odyssey installation with its host environment file, the NaviDrive environment, the checkpoint in ckpts/
#  and the annotations group of the data release (docs/odyssey.md). Odyssey renders the cameras itself.
# =============================================================================
set -e

BASE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)


# ---- configuration ----------------------------------------------------------
ODYSSEY_ROOT=${ODYSSEY_ROOT:-/path/to/Odyssey}           # the Odyssey repository
HOST_ENV=${HOST_ENV:-$HOME/odyssey_env.sh}                # Odyssey host environment (its scripts/host_env.example.sh)
MODE=${MODE:-full}                                        # check | debug | full
GPUS=${GPUS:-0,1,2,3}                                     # check and debug use the first one
export NAVIDRIVE_PYTHON=${NAVIDRIVE_PYTHON:-$(command -v python)}                  # interpreter of the NaviDrive env
export OPENSCENE_DATA_ROOT=$(realpath -m "${OPENSCENE_DATA_ROOT:-$BASE/dataset}")   # holds annotations/sd_map
AGENT=$BASE/odyssey/navidrive.yaml


# ---- inputs -----------------------------------------------------------------
[ -d "$ODYSSEY_ROOT/OdysseyBenchmark" ] || { echo "ODYSSEY_ROOT is not the Odyssey repository: $ODYSSEY_ROOT"; exit 1; }
[ -s "$HOST_ENV" ] || { echo "Odyssey host environment not found: $HOST_ENV"; exit 1; }
[ -s "$BASE/ckpts/navidrive_15ep.ckpt" ] || { echo "checkpoint not found: $BASE/ckpts/navidrive_15ep.ckpt"; exit 1; }
ls "$OPENSCENE_DATA_ROOT"/annotations/sd_map/osm_raw_*.json > /dev/null 2>&1 \
    || { echo "SD map not found under $OPENSCENE_DATA_ROOT/annotations/sd_map (download the annotations group)"; exit 1; }
[ -x "$NAVIDRIVE_PYTHON" ] || { echo "NAVIDRIVE_PYTHON is not an interpreter: $NAVIDRIVE_PYTHON"; exit 1; }
source "$HOST_ENV"
cd "$ODYSSEY_ROOT"


# ---- run --------------------------------------------------------------------
case "$MODE" in
    check) CUDA_VISIBLE_DEVICES=${GPUS%%,*} "$ODYSSEY_SIM_PY" -m odyssey_runtime check --agent "$AGENT" --run
           exit 0 ;;
    debug) AGENT_CONFIG=$AGENT GPUS=${GPUS%%,*} bash OdysseyBenchmark/scripts/run_evaluation_debug.sh
           OUT=experiments/simulation/eval_navidrive_debug ;;
    full)  AGENT_CONFIG=$AGENT GPUS=$GPUS bash OdysseyBenchmark/scripts/run_evaluation_multi.sh
           OUT=experiments/simulation/eval_navidrive ;;
    *)     echo "MODE must be check, debug or full"; exit 1 ;;
esac


# ---- results sheet ----------------------------------------------------------
"$ODYSSEY_SIM_PY" OdysseyBenchmark/tools/merge_results.py -f "$OUT"
echo "results -> $ODYSSEY_ROOT/$OUT"
