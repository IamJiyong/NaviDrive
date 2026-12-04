# Training and Evaluation

The agent lives in [`navsim/agents/navidrive/`](../navsim/agents/navidrive) and is configured by
[`navsim/planning/script/config/common/agent/navidrive.yaml`](../navsim/planning/script/config/common/agent/navidrive.yaml).
Four scripts at the repository root drive the pipeline; each keeps its settings in one block at the top, and reads
`OPENSCENE_DATA_ROOT` / `NAVSIM_EXP_ROOT` from the environment when they are set.

| Script | Role | Hardware |
| --- | --- | --- |
| [`cache.sh`](../cache.sh) | feature caches of `navtrain` and CFN Aug, the `navtest` metric cache | CPU |
| [`train.sh`](../train.sh) | training, 15 epochs | 8 GPUs (about 33 h on B200) and free CPU cores |
| [`test_odyssey.sh`](../test_odyssey.sh) | closed-loop evaluation on Odyssey ([odyssey.md](odyssey.md)) | GPUs |
| [`test_navsim.sh`](../test_navsim.sh) | `navtest` predictions, then EPDMS | 1 GPU, then CPU |

## 1. Caching

```bash
bash cache.sh            # all steps
STEPS=3 bash cache.sh    # evaluation only: the navtest metric cache
```

| Step | Output | Needed by |
| --- | --- | --- |
| 1 `navtrain` feature cache | `exp/cache/navtrain` | `train.sh` |
| 2 CFN Aug feature cache | `exp/cache/cfn_aug` | `train.sh` |
| 3 `navtest` metric cache (NAVSIM v2) | `exp/metric_cache_v2/navtest` | `test_navsim.sh` |

`cache.sh` and the training's safety ground truth run on Ray, which puts its sockets under `TMPDIR` (default `/tmp`).
Unix socket paths are limited to 107 bytes, so if you set `TMPDIR`, keep it short.

The feature caches store image paths, not images: the cameras are read and augmented while training. Each sample's SD
route comes from `annotations/route_index/<split>.npz`, chosen by the split name (`navtrain`, `cfn_aug`, `navtest`).
Step 2 writes a split config for the CFN Aug samples into `exp/hydra_cfg/`, because the CFN Aug logs hold several
synthetic samples each and the samples are selected by token (`annotations/cfn_aug_train_tokens.txt`).

## 2. Training

```bash
bash train.sh
```

One run trains the whole model from scratch except the image backbone, which starts from DINOv3 ViT-S/16 (timm
downloads it from Hugging Face on the first run): 15 epochs, 8 GPUs x 8 samples, learning rate 1.4e-4, on 150,109
samples (the 85,109 `navtrain` training samples and the 65,000 CFN Aug samples). Validation, every 5 epochs, uses
the 18,179 samples of the `navtrain` validation logs. A checkpoint is written every epoch
under `exp/training/navidrive/lightning_logs/checkpoints/`.

The Safety Guardrail is supervised with the PDM sub-scores of the model's own candidate trajectories. They are computed
during training: every GPU process simulates its batch's candidates on a Ray CPU pool
(`agent.config.safety_target_ray_threads`, default 8) against the released metric caches and static map blobs in
`safety_gt/`. The node therefore needs free CPU cores next to the GPUs.

To change the global batch, scale `LR` with it. To resume a stopped run, add `"resume_from='<.../last.ckpt>'"` to
the `run_training.py` arguments in `train.sh`.

## 3. Odyssey evaluation

```bash
ODYSSEY_ROOT=/path/to/Odyssey HOST_ENV=~/odyssey_env.sh MODE=check bash test_odyssey.sh   # build + 20-step rollout
ODYSSEY_ROOT=/path/to/Odyssey HOST_ENV=~/odyssey_env.sh MODE=full bash test_odyssey.sh    # 100 scenes x {nr, r}
```

NaviDrive drives Odyssey's scenes closed loop through its agent config `odyssey/navidrive.yaml`; `MODE=debug` runs
three short scenes, and every mode except `check` ends with Odyssey's results sheet. Setup and details:
[odyssey.md](odyssey.md).

## 4. NAVSIM evaluation

```bash
bash test_navsim.sh
```

Stage 1 runs the model on the 12,146 `navtest` scenarios and saves its candidate trajectories with their Safety
Guardrail scores. Stage 2 (`tools/reselect_inertial.py`) applies the NAVSIM scoring setting listed in `test_navsim.sh` and
writes the selected trajectory of each scenario to `exp/evaluation/navidrive_navtest/predictions_navsim.pkl`. Stage 3
scores it with the official NAVSIM v2 scorer in [`navsim_v2/`](../navsim_v2) (one stage, non-reactive traffic) and
prints the sub-scores and EPDMS.
