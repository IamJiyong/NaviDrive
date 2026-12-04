# Third-party notices

The code in this repository is released under the MIT License (`LICENSE`), except for the parts below, which keep
their own licences.

## Code in this repository

| Path | Origin | Licence |
| --- | --- | --- |
| `navsim/` (the devkit: data loading, caching, training and evaluation entry points, PDM scoring) | [NAVSIM](https://github.com/autonomousvision/navsim) v1, modified | Apache-2.0 |
| `navsim/planning/simulation/planner/pdm_planner/` | PDM-Closed from [tuPlan Garage](https://github.com/autonomousvision/tuplan_garage) (through NAVSIM) | Apache-2.0 |
| `navsim_v2/` | [NAVSIM](https://github.com/autonomousvision/navsim) v2, commit `0a380a9`, unmodified except the added `navsim/agents/load_traj_agent.py` and its agent config | Apache-2.0 (`navsim_v2/LICENSE`) |
| `navsim/agents/navidrive/modules/blocks.py` (positional embedding helpers) | [DAB-DETR](https://github.com/IDEA-Research/DAB-DETR) | Apache-2.0 |
| `navsim/agents/navidrive/sd_map_features.py` (`simplify_graph`) | [OSMnx](https://github.com/gboeing/osmnx) 1.5.1, Copyright Geoff Boeing | MIT (`navsim/agents/navidrive/OSMNX_LICENSE`) |
| `trajectory_anchors/trajectory_anchors_256.npy` | 256 trajectories of the [GTRS](https://github.com/NVlabs/GTRS) 16,384-trajectory vocabulary | Apache-2.0 |

## Installed separately

| Package | Used for | Licence |
| --- | --- | --- |
| [nuplan-devkit](https://github.com/motional/nuplan-devkit) | maps, scenario and simulation types | Apache-2.0 |
| [MMCV](https://github.com/open-mmlab/mmcv), [MMEngine](https://github.com/open-mmlab/mmengine), [MMDetection](https://github.com/open-mmlab/mmdetection) | transformer building blocks, registries | Apache-2.0 |
| [timm](https://github.com/huggingface/pytorch-image-models) | image backbone | Apache-2.0 |

## Model weights

The released checkpoint contains an image backbone fine-tuned from
[DINOv3](https://github.com/facebookresearch/dinov3) ViT-S/16 (`timm/vit_small_patch16_dinov3.lvd1689m`), whose use is
subject to the DINOv3 License.

## Data

The released data (`download/`) is derived from nuPlan and OpenScene, so the
[nuPlan terms of use](https://www.nuscenes.org/terms-of-use) apply. The SD maps are built from
[OpenStreetMap](https://www.openstreetmap.org/copyright) data, available under the Open Database License (ODbL).
