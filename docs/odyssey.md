# Closed-loop evaluation on Odyssey

[Odyssey](https://snu-adr.github.io/Odyssey-Page/) is NaviDrive's main benchmark: the planner drives 100
reconstructed nuPlan scenes closed loop, up to 200 s each, with the route given as an SD map. NaviDrive runs in it
through [`odyssey/navidrive.yaml`](../odyssey/navidrive.yaml), an Odyssey agent config, and
[`odyssey/navidrive_adapter.py`](../odyssey/navidrive_adapter.py), its planner adapter.

## Setup

1. Install Odyssey following its `docs/installation.md` (simulator environment, scenes, renderer weights, nuPlan
   maps) and check the host with its `tools/check_env.py`.
2. The planner runs in the NaviDrive environment ([install.md](install.md)) and needs the released checkpoint in
   `ckpts/` and the `annotations` group of the data release (the SD map); Odyssey renders the cameras itself.
3. Set the two variables the agent config reads:

```bash
export NAVIDRIVE_PYTHON=/path/to/envs/navidrive/bin/python   # interpreter of the NaviDrive environment
export OPENSCENE_DATA_ROOT=/path/to/dataset                  # holds annotations/sd_map/osm_raw_<city>.json
```

## Running

`test_odyssey.sh` at the repository root runs it; set the paths in its configuration block (or in the environment):

```bash
ODYSSEY_ROOT=/path/to/Odyssey HOST_ENV=~/odyssey_env.sh MODE=check bash test_odyssey.sh            # build + 20-step rollout
ODYSSEY_ROOT=/path/to/Odyssey HOST_ENV=~/odyssey_env.sh MODE=full GPUS=0,1,2,3 bash test_odyssey.sh  # 100 scenes x {nr, r}
```

`MODE=debug` (three short scenes) is in between. Every mode except `check` ends with
Odyssey's results sheet. The same runs by hand, from the Odyssey repository after sourcing its environment:

```bash
AGENT=/path/to/NaviDrive/odyssey/navidrive.yaml
python -m odyssey_runtime check --agent $AGENT --run
AGENT_CONFIG=$AGENT GPUS=0,1,2,3 bash OdysseyBenchmark/scripts/run_evaluation_multi.sh
python OdysseyBenchmark/tools/merge_results.py -f experiments/simulation/eval_navidrive
```

Results go to `experiments/simulation/eval_navidrive` (Odyssey's `docs/results-format.md`). The check with a model
build should end with `ok  the plan changes with the SD route (fed via targets)`.

## What the adapter feeds the model

- **Cameras:** CAM_L0, CAM_F0 and CAM_R0 at -1.0, -0.5 and 0.0 s, read from the rendered JPEG files with
  NaviDrive's own image loading, as in training.
- **SD map:** the released OSM SD map; the city comes from the Odyssey route file.
- **SD route:** the Odyssey route as `route_centerline` targets, and the route flag of every SD-map point, rebuilt
  each step from the SD segments that lie on the route.
- **Ego status:** velocity and acceleration; no driving command.

The plan is the model's own selection (Safety Guardrail filter and imitation score, generalist expert at low
meta-action confidence). Runs are deterministic on a given
GPU model: seed 0 and deterministic CUDA algorithms.
