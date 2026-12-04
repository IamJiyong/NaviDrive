# NAVSIM v2 (for EPDMS)

The official [NAVSIM](https://github.com/autonomousvision/navsim) v2 code at commit `0a380a9` (Apache-2.0, `LICENSE`),
used only to score NaviDrive's navtest predictions with the Extended PDM Score (one stage, non-reactive) and to build
the metric cache that scoring needs. The only addition is `navsim/agents/load_traj_agent.py` (+ its agent config),
which feeds a `predictions.pkl` ({token: (8, 3) poses}) to the scorer.

Its package is also named `navsim`, so it runs with `PYTHONPATH=navsim_v2` from inside this folder, as `cache.sh`
(step 3) and `test_navsim.sh` (stage 2) do. Never put both trees on the path at once.
