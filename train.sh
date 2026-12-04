#!/bin/bash
# =============================================================================
#  NaviDrive - Training
#
#  navtrain + CFN Aug, 15 epochs, global batch 64 (8 GPUs x 8), the setting of the released checkpoint
#  (about 33 hours on 8 B200 GPUs). Needs the feature caches of cache.sh (steps 1 and 2) and the released
#  annotations, safety ground truth and OpenScene occupancy labels (docs/install.md).
#  The Safety Guardrail ground truth is computed during training by simulating the model's own candidates on a
#  Ray CPU pool (safety_target_ray_threads per GPU process), so the node needs free CPU cores as well.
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
export OMP_NUM_THREADS=8


# ---- configuration ----------------------------------------------------------
NGPU=8                                  # GPUs on this node
BATCH=8                                 # samples per GPU (global batch = NGPU x BATCH; paper: 64)
LR=1.4e-4                               # for global batch 64
EPOCHS=15
EXPERIMENT=training/navidrive           # outputs -> $NAVSIM_EXP_ROOT/$EXPERIMENT

NAVTRAIN_CACHE=$NAVSIM_EXP_ROOT/cache/navtrain
CFN_AUG_CACHE=$NAVSIM_EXP_ROOT/cache/cfn_aug
ANN=$OPENSCENE_DATA_ROOT/annotations
SAFETY_GT=$OPENSCENE_DATA_ROOT/safety_gt


# ---- inputs -----------------------------------------------------------------
# Missing occupancy labels do not stop training (samples without one only skip the occupancy loss), so check them here.
for p in "$NAVTRAIN_CACHE" "$CFN_AUG_CACHE" "$SAFETY_GT/navtrain_metric_cache" "$SAFETY_GT/navtrain_blob" \
         "$SAFETY_GT/cfn_aug_metric_cache" "$SAFETY_GT/cfn_aug_blob" "$OPENSCENE_DATA_ROOT/openscene-v1.0/occupancy/trainval"; do
    [ -n "$(ls -A "$p" 2>/dev/null | head -1)" ] || { echo "missing or empty: $p (docs/install.md, cache.sh)"; exit 1; }
done


# ---- training ---------------------------------------------------------------
# The CFN Aug samples listed in cfn_aug_train_tokens.txt all go to the training set; validation uses the navtrain
# validation logs. Every training sample needs a meta-action label, so the label file covers both sets.
torchrun --nnodes=1 --nproc_per_node=$NGPU navsim/planning/script/run_training.py \
    agent=navidrive \
    train_test_split=navtrain \
    experiment_name=$EXPERIMENT \
    cache_path=$NAVTRAIN_CACHE \
    use_cache_without_dataset=true \
    trainer.params.num_nodes=1 \
    ++trainer.params.devices=$NGPU \
    trainer.params.max_epochs=$EPOCHS \
    ++trainer.params.check_val_every_n_epoch=5 \
    ++trainer.params.num_sanity_val_steps=0 \
    ++trainer.params.gradient_clip_val=1.0 \
    dataloader.params.batch_size=$BATCH \
    dataloader.params.num_workers=8 \
    syncbn=true \
    agent.lr=$LR \
    ++agent.config.scheduler_epoch=$EPOCHS \
    every_n_epochs=1 \
    ++agent.config.safety_target_metric_cache_path=$SAFETY_GT/navtrain_metric_cache \
    ++agent.config.safety_target_blob_dir=$SAFETY_GT/navtrain_blob \
    "++agent.config.extra_cache_paths='$CFN_AUG_CACHE'" \
    "++agent.config.extra_cache_train_tokens='$ANN/cfn_aug_train_tokens.txt'" \
    "++agent.config.safety_target_metric_cache_extra_paths='$SAFETY_GT/cfn_aug_metric_cache'" \
    "++agent.config.safety_target_blob_extra_dirs='$SAFETY_GT/cfn_aug_blob'" \
    "++agent.config.meta_action_label_path='$ANN/meta_action/navtrain_cfn_aug.pkl'"

echo "done -> $NAVSIM_EXP_ROOT/$EXPERIMENT/lightning_logs/checkpoints/last.ckpt"
