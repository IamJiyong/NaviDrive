# Installation

## Environment

NaviDrive was trained and evaluated with Python 3.10, PyTorch 2.7.0 (CUDA 12.8), NumPy 2 and MMCV 2.1.0. MMCV
2.1.0 has no prebuilt wheel for PyTorch 2.7, so it is compiled against the installed PyTorch; that needs a CUDA 12.8
compiler, which conda provides.

```bash
conda create -n navidrive python=3.10 -y
conda activate navidrive

# 1. PyTorch (CUDA 12.8 wheels)
pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128

# 2. Python packages (versions of the training environment)
pip install -r requirements.txt

# 3. nuplan-devkit without its dependency pins (they require NumPy 1)
pip install --no-deps "nuplan-devkit @ git+https://github.com/motional/nuplan-devkit.git@nuplan-devkit-v1.2"

# 4. MMCV 2.1.0 with its CUDA ops, built against the installed PyTorch (its setup.py needs setuptools < 70;
#    conda puts the CUDA headers and libraries under targets/x86_64-linux)
conda install -y -c nvidia/label/cuda-12.8.1 cuda-nvcc cuda-cudart-dev cuda-libraries-dev
pip install "setuptools<70" wheel
export CUDA_HOME=$CONDA_PREFIX
export CPATH=$CONDA_PREFIX/targets/x86_64-linux/include LIBRARY_PATH=$CONDA_PREFIX/targets/x86_64-linux/lib
MMCV_WITH_OPS=1 FORCE_CUDA=1 TORCH_CUDA_ARCH_LIST="8.0;8.6;8.9;9.0;10.0;12.0" \
    pip install --no-build-isolation mmcv==2.1.0

python -c "import torch, mmcv.ops, nuplan; print(torch.__version__, torch.cuda.is_available())"
```

`TORCH_CUDA_ARCH_LIST` only needs the architecture of your GPUs (for example `8.9` for RTX 40xx, `10.0` for B200);
listing fewer makes the build faster (about 15 minutes for one architecture on 6 cores). The scripts set `PYTHONPATH` to the repository themselves, so the code is not installed as a
package.

## Data

Everything lives under one data root, `$OPENSCENE_DATA_ROOT` (the scripts default to `dataset/` in the repository; a
symlink is fine). Caches and outputs go to `$NAVSIM_EXP_ROOT` (default `exp/`). Set both in your shell first:

```bash
export OPENSCENE_DATA_ROOT=$PWD/dataset
export NAVSIM_EXP_ROOT=$PWD/exp
```

**1. NAVSIM.** Download the nuPlan maps, the `navtrain` logs and camera images, and the `navtest` (`test`) split with
the scripts of [NAVSIM](https://github.com/autonomousvision/navsim/blob/main/docs/install.md)
(`download_maps.sh`, `download_navtrain_hf.sh`, `download_test.sh`). Only the cameras CAM_F0, CAM_L0 and CAM_R0 are
used.

**2. OpenScene occupancy (training only).** The occupancy head is trained on the
[OpenScene](https://github.com/OpenDriveLab/OpenScene) occupancy labels. The NAVSIM logs refer to them as
`dataset/openscene-v1.0/occupancy/...`; NaviDrive reads that path below `$OPENSCENE_DATA_ROOT`, so unpack the
`trainval` labels into `$OPENSCENE_DATA_ROOT/openscene-v1.0/occupancy/trainval/`. Samples without a label are
trained without the occupancy loss.

**3. The NaviDrive release.** `download/download_navidrive_data.py` (standard library only) downloads the archives
listed in `download/MANIFEST.json` from Google Drive, checks each SHA-256 and unpacks it into the data root. A run that
stops resumes where it left off. Some CFN Aug samples reuse the original log images; their image archives hold
links, which the script skips, and the files come in the `cfn_aug_cam*_links_*` archives of the same group.

```bash
python download/download_navidrive_data.py --root $OPENSCENE_DATA_ROOT                         # all but cfn_aug_cam5
python download/download_navidrive_data.py --root $OPENSCENE_DATA_ROOT --groups annotations    # evaluation only
```

| Group | Size | Needed for |
| --- | ---: | --- |
| `annotations` | 0.4 GB | everything |
| `safety_gt_navtrain` (metric caches and map blobs preprocessed from the NAVSIM `navtrain` logs and nuPlan maps) | 42.0 GB | training |
| `cfn_aug_logs`, `cfn_aug_cam3`, `safety_gt_cfn_aug` | 287.2 GB | training with CFN Aug |
| `cfn_aug_cam5` | 451.1 GB | not used by the model |

The resulting layout:

```
$OPENSCENE_DATA_ROOT/
├── maps/                                            nuPlan maps                       (NAVSIM)
├── navsim_logs/
│   ├── trainval/, test/                             logs                              (NAVSIM)
│   └── synthetic_laneshift_v10/                     CFN Aug logs                      (release)
├── sensor_blobs/
│   ├── trainval/, test/                             camera images                     (NAVSIM)
│   └── synthetic_laneshift_v10/                     CFN Aug images                    (release)
├── openscene-v1.0/occupancy/trainval/               occupancy labels                  (OpenScene)
├── annotations/                                                                       (release)
│   ├── route_index/{navtrain,navtest,cfn_aug}.npz   SD route of every sample
│   ├── sd_map/osm_raw_<city>.json                   OSM SD map of each city
│   ├── meta_action/{navtrain,navtrain_cfn_aug}.pkl  meta-action labels
│   └── cfn_aug_train_tokens.txt                     the 65,000 CFN Aug training samples
└── safety_gt/{navtrain,cfn_aug}_{metric_cache,blob}/  metric caches + map blobs from the logs above (release)
```

**4. The checkpoint.** Download it into `ckpts/` and check it:

```bash
mkdir -p ckpts
curl -L -o ckpts/navidrive_15ep.ckpt \
    "https://drive.usercontent.google.com/download?id=1b6Dts6fxUEzNhiGSmLF9qmNZ9C5NO_zX&export=download&confirm=t"
sha256sum ckpts/navidrive_15ep.ckpt   # 8089d2fd7d898ebbbb400d60ef44694928f2e2a0e477906814976017924f5c71
```
