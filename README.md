<div align="center">

<img src="assets/navidrive_logo.svg" alt="NaviDrive" width="550">

# NaviDrive: Navigation Reasoning with Intent-Specific Experts for End-to-End Autonomous Driving

[Jungho Kim](https://kimjh7669.github.io/)<sup>1*</sup>,
[Jiyong Oh](https://scholar.google.com/citations?hl=en&user=C10ysNMAAAAJ)<sup>1*</sup>,
[Seunghoon Yu](https://scholar.google.com/citations?user=RJnWLIUAAAAJ&hl=en)<sup>1*</sup>,
[Heecheol Yoo](https://scholar.google.com/citations?user=bwJ1KkcAAAAJ&hl=en)<sup>1*</sup>,
[Jeongseok Moon](https://github.com/jeongseokmoon)<sup>1</sup>,
Geonho Bang<sup>1</sup>,
Sungoh Jeong<sup>2</sup>,
Soonmin Hwang<sup>2</sup>,
[Jun Won Choi](https://scholar.google.com/citations?user=IHH2PyYAAAAJ&hl=en)<sup>1†</sup>

<sup>1</sup>Seoul National University &nbsp;&nbsp; <sup>2</sup>Hanyang University

<sup>*</sup> Equal contribution &nbsp;&nbsp; <sup>†</sup> Corresponding author

[![arXiv](https://img.shields.io/badge/arXiv-2612.07032-b31b1b.svg)](https://arxiv.org/abs/2612.07032)
[![Project Page](https://img.shields.io/badge/Project-Page-blue)](https://iamjiyong.github.io/NaviDrive-Page/)
[![Data](https://img.shields.io/badge/Data-Google%20Drive-34A853?logo=googledrive&logoColor=white)](https://drive.google.com/drive/folders/1zZ-XxEgsqZngm_aC5mawE78SPQEji7XQ)

</div>

## Overview

Following a route takes navigation reasoning, such as moving into the right lane well before a turn. **NaviDrive**
first decides the navigation intent from the SD route and the cameras, then plans a trajectory that carries it out.
Its main benchmark is closed-loop driving on [Odyssey](https://snu-adr.github.io/Odyssey-Page/).

<p align="center">
  <img src="assets/architecture.webp" alt="NaviDrive architecture" width="100%">
</p>

| Component | Role |
| --- | --- |
| **Scene Encoder** | BEV features from three front cameras and the SD map |
| **IntentGuide** | predicts one of five navigation meta-actions and its confidence from the SD route and BEV features |
| **IntentExpert** | plans candidates with the meta-action's expert, or a generalist at low confidence; its **Safety Guardrail** drops unsafe candidates and picks the best |

### Counterfactual Navigation Augmentation (CFN Aug)

Lane changes and turns are rare in real driving logs. CFN Aug creates them from existing scenes: **Lane Deviation**
moves the ego vehicle off the route's lane, and **Route Redirection** changes the route at an intersection. The
3DGS-reconstructed scene is then rendered with a pseudo ground-truth trajectory for the required maneuver.

<p align="center">
  <img src="assets/cfn_aug.webp" alt="CFN Aug pipeline" width="70%">
</p>

NaviDrive is trained on 85k `navtrain` and 65k CFN Aug samples; the CFN Aug samples are part of this release.

## Results

### Closed loop: Odyssey (main benchmark)

100 reconstructed nuPlan scenes driven closed loop with an SD route. RouteDS is the main score.

<table>
  <thead>
    <tr><th rowspan="2">Method</th><th colspan="7">Non-reactive traffic</th><th colspan="7">Reactive traffic</th></tr>
    <tr><th>RouteDS</th><th>RC</th><th>SDC</th><th>PLCA</th><th>PLCS</th><th>P<sub>col</sub></th><th>P<sub>off</sub></th><th>RouteDS</th><th>RC</th><th>SDC</th><th>PLCA</th><th>PLCS</th><th>P<sub>col</sub></th><th>P<sub>off</sub></th></tr>
  </thead>
  <tbody>
    <tr><td>LTF</td><td>20.1</td><td><b>99.1</b></td><td>95</td><td>57.1</td><td>56.1</td><td>0.43</td><td>0.63</td><td>23.0</td><td><b>99.3</b></td><td>93</td><td>53.6</td><td>52.6</td><td>0.48</td><td>0.63</td></tr>
    <tr><td>ReCogDrive</td><td>21.5</td><td>53.5</td><td>83</td><td>74.4</td><td>55.8</td><td>0.69</td><td>0.83</td><td>26.3</td><td>55.9</td><td>84</td><td>75.6</td><td>56.7</td><td>0.77</td><td>0.83</td></tr>
    <tr><td>DiffusionDrive</td><td>35.9</td><td>96.1</td><td><b>100</b></td><td>82.0</td><td>80.5</td><td>0.51</td><td>0.76</td><td>41.0</td><td>97.6</td><td><b>100</b></td><td>81.2</td><td>80.2</td><td>0.57</td><td>0.76</td></tr>
    <tr><td>DrivoR</td><td>36.5</td><td>83.6</td><td>90</td><td>72.8</td><td>66.0</td><td>0.65</td><td>0.86</td><td>41.4</td><td>82.9</td><td>89</td><td>71.8</td><td>66.0</td><td>0.74</td><td>0.88</td></tr>
    <tr><td>SafeDrive</td><td>44.4</td><td>84.7</td><td>82</td><td>75.0</td><td>69.8</td><td>0.75</td><td>0.89</td><td>48.9</td><td>83.6</td><td>79</td><td>73.8</td><td>69.5</td><td>0.85</td><td>0.89</td></tr>
    <tr><td>SafeDrive<sup>*</sup></td><td>54.4</td><td>93.6</td><td>96</td><td>76.7</td><td>72.7</td><td>0.74</td><td>0.90</td><td>56.1</td><td>91.0</td><td>96</td><td>77.7</td><td>74.1</td><td>0.79</td><td>0.89</td></tr>
    <tr><td><b>NaviDrive</b></td><td><b>74.4</b></td><td>98.8</td><td><b>100</b></td><td><b>94.7</b></td><td><b>93.0</b></td><td><b>0.81</b></td><td><b>0.97</b></td><td><b>78.1</b></td><td>98.8</td><td>99</td><td><b>93.6</b></td><td><b>93.0</b></td><td><b>0.86</b></td><td><b>0.97</b></td></tr>
  </tbody>
</table>

Baselines are trained on `navtrain`; NaviDrive also uses CFN Aug.

### Open loop: NAVSIM

`navtest`, EPDMS (NAVSIM v2 scorer). All methods take the SD route as input and are trained on `navtrain` with CFN Aug.

| Method | NC | DAC | DDC | EP | TTC | LK | EC | EPDMS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| LTF | 97.7 | 95.8 | 99.6 | 87.6 | 96.8 | 96.6 | 86.9 | 87.4 |
| DiffusionDrive | 97.9 | 95.9 | 99.5 | 87.7 | 97.1 | 96.5 | 87.1 | 87.7 |
| SafeDrive | 98.6 | 98.1 | 99.3 | 87.0 | 98.1 | 96.1 | 80.4 | 89.0 |
| DrivoR | 98.9 | **98.8** | 98.8 | **92.3** | 98.3 | 94.9 | 78.9 | 90.5 |
| **NaviDrive** | **99.3** | 98.7 | **99.8** | 85.0 | **98.7** | **97.0** | **87.3** | **90.8** |

All numbers are the ones reported in the paper.

## Getting Started

| Guide | Covers |
| --- | --- |
| [docs/install.md](docs/install.md) | environment, data, checkpoint |
| [docs/odyssey.md](docs/odyssey.md) | closed-loop evaluation on Odyssey (`test_odyssey.sh`) |
| [docs/train_eval.md](docs/train_eval.md) | training (`cache.sh`, `train.sh`) and the open-loop NAVSIM evaluation (`test_navsim.sh`) |

**Data:** the NaviDrive data release is on [Google Drive](https://drive.google.com/drive/folders/1zZ-XxEgsqZngm_aC5mawE78SPQEji7XQ)
(downloader: `download/download_navidrive_data.py`).

| Checkpoint | Training | Download |
| --- | --- | :---: |
| `navidrive_15ep.ckpt` | `navtrain` + CFN Aug, 15 epochs | [Google Drive](https://drive.google.com/file/d/1b6Dts6fxUEzNhiGSmLF9qmNZ9C5NO_zX/view) |

## Citation

```bibtex
@article{kim2026navidrive,
  title={NaviDrive: Navigation Reasoning with Intent-Specific Experts for End-to-End Autonomous Driving},
  author={Kim, Jungho and Oh, Jiyong and Yu, Seunghoon and Yoo, Heecheol and Moon, Jeongseok and Bang, Geonho and Jeong, Sungoh and Hwang, Soonmin and Choi, Jun Won},
  journal={arXiv preprint arXiv:2612.07032},
  year={2026}
}
```

## License

- The code is released under the [MIT License](LICENSE). It builds on the NAVSIM devkit (Apache-2.0); files taken
  from other projects keep their licences, listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
- The checkpoint's image backbone is fine-tuned from DINOv3 ViT-S/16, so its use is subject to the DINOv3 License.
- The released data is derived from nuPlan and OpenScene, so the [nuPlan terms of use](https://www.nuscenes.org/terms-of-use)
  apply. The SD maps are built from [OpenStreetMap](https://www.openstreetmap.org/copyright) data (ODbL).

## Acknowledgements

NaviDrive builds on [NAVSIM](https://github.com/autonomousvision/navsim),
[nuPlan](https://www.nuscenes.org/nuplan), [OpenScene](https://github.com/OpenDriveLab/OpenScene),
[SafeDrive](https://github.com/SPA-junghokim/SafeDrive), [Odyssey](https://snu-adr.github.io/Odyssey-Page/),
[GTRS](https://github.com/NVlabs/GTRS), [SimpleBEV](https://github.com/aharley/simple_bev),
[MTGS](https://github.com/OpenDriveLab/MTGS), [NVIDIA Fixer](https://github.com/nv-tlabs/Fixer), [OSMnx](https://github.com/gboeing/osmnx) and
[MMCV](https://github.com/open-mmlab/mmcv).
