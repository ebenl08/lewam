# LeWAM fork

This folder is a fork of [LeWAM](https://github.com/MinghaoFu/lewam) (upstream commit `802781d`), pulled into the monorepo with `git subtree`. Our fork is [ebenl08/lewam](https://github.com/ebenl08/lewam). The original LeWAM README (paper, install, data, training, evaluation, main results) is kept unchanged as [SOURCE_README.md](SOURCE_README.md); [docs/DATA.md](docs/DATA.md) and [docs/REPRODUCE.md](docs/REPRODUCE.md) are also upstream's and unchanged. This file covers what we added: beam search over LeWAM's flow-policy samples, a TRM plan score, latent-space failure diagnosis, planner latency timing, and eval harnesses for TwoRoomHard, AnyGoal and the comparison against the stable-worldmodel planners.

## Setup

Upstream installer, conda env `lewam` (Python 3.11):

```bash
bash install.sh lewam cu128          # conda env, torch for CUDA 12.8, pip install -e ., robomimic, dexmimicgen
conda activate lewam
export STABLEWM_HOME=/path/to/storage MUJOCO_GL=egl
MUJOCO_GL=egl python scripts/check_envs.py
```

The AnyGoal envs also need a clone of [galilai-group/AnyGoal](https://github.com/galilai-group/AnyGoal) at the repo-root `external/AnyGoal`. Run everything from `playground/lewam/`.

## Data

Datasets in `$STABLEWM_HOME/datasets/` (format in [docs/DATA.md](docs/DATA.md)); released checkpoints load by name (`policy=lewam-pusht`). `data` is a git-ignored symlink to the data disk holding our eval outputs, manifests and TRM heads; it has its own README and is mirrored to the Hugging Face dataset `EfficientWM/experiment-data`, folder `lewam/`.

## Training and evaluation

Entry points are upstream's: `scripts/train_lewam.py --config-name gr|tc` and `scripts/eval_lewam.py --config-name <task>`. Eval keys we added (all in [configs/eval/base.yaml](configs/eval/base.yaml)):

| Key | Values |
|---|---|
| `eval.plan_mode` | adds `beam` (`beam_width`, `beam_children`, `beam_prune=topk\|soft`, `beam_tau`, `beam_score=goal\|astar`, `beam_grad`) |
| `eval.objective`, `eval.trm_head` | `mse` or `trm` with a head weights file |
| `eval.horizon_schedule`, `eval.plan_cost_window` | `adaptive` / `constant` goal horizon; goal cost window |
| `eval.goal_anchored` | goal = episode's last frame |
| `output_dir`, `eval.save_video`, `eval.log_states`, `eval.timing`, `eval.timing_detail` | outputs, per-step states, CUDA-event latency |

```bash
python scripts/eval_lewam.py --config-name tworoom_hard policy=lewam-tworoom seed=8902 \
    eval.mode=lewam_plan eval.plan_mode=beam eval.beam_prune=soft eval.beam_tau=3 output_dir=data/beam_smoke/<run>
```

Our launchers pin GPUs by UUID and take `TEST_RUN=1` to print commands without running:

| Launcher | Experiment |
|---|---|
| `scripts/paper_repro/run.sh` | Paper reproduction: tasks × {reactive, best-of-32, gradient} × seeds 42, 0, 1. |
| `scripts/planner_comparison/{run,latency,bench,profile_nsys}.sh` | LeWAM vs stable-worldmodel CEM / iCEM / LeFlow on PushT: success grids, latency, Nsight profiles. |
| `scripts/tworoom_hard/run.sh` | LeWAM on TwoRoomHard using manifests exported from the stable-worldmodel runs. |
| `scripts/beam_tree/run_jobs.sh` | Beam-search runs from a job file (`env arm seed` per line). |
| `scripts/anygoal/run_jobs_cube.sh` | AnyGoal Cube variants scored with AnyGoal's criteria. |
| `scripts/trm/{cache_train,sweep,probe_fixed}.sh` | TRM head: latent cache, training, sweep, probe. |
| `scripts/diagnose/` | Latent banks and traced eval for failure diagnosis. |

Example: `GPUS="1 5" PER_GPU=3 TEST_RUN=1 bash scripts/paper_repro/run.sh`.

## Layout of our additions

| Path | Contents |
|---|---|
| `lewam/eval/beam_tree/` | Beam planner over imagined latents: top-k or soft pruning, A* score, optional gradient refinement. |
| `lewam/eval/timing.py` | CUDA-event latency per replan, plan and stage. |
| `lewam/trm/` | TRM head on frozen LeWAM latents: cache, pairs, trainer, probe, planner objective. |
| `lewam/diagnose/` | Latent traces, kNN latent banks and env adapters to split failures into encoder, predictor or search. |
| `lewam/envs/{anygoal_env,tworoom_hard_env,pointmaze_harness_env}.py` | AnyGoal variants, TwoRoomHard manifest mode, PointMaze random start/goal harness. |
| `configs/eval/` | Added `avoidt`, `stackt`, `pusht_antigoal`, `tworoom_route`, `cube_hop`, `cube_diagonal`, `tworoom_hard`, `pointmaze_harness`, `reacher_original`; `configs/trm/train.yaml`. |
| `scripts/{paper_repro,planner_comparison,tworoom_hard,beam_tree,anygoal,trm,diagnose}/` | Launchers above. |
| `analysis/` | Statistics and plots per experiment (bootstrap CIs, heatmaps, latency). |
| `tests/` | 7 test files of ours (`test_beam_planner`, `test_trm_*`, `test_diagnose`, `test_goal_anchored`, `test_planner_comparison`, `test_anygoal_cube_metrics`). |

Upstream files we changed: `configs/eval/base.yaml`, `lewam/eval/{build,episodes,planners,policy}.py`, `lewam/envs/dexmimicgen_env.py`, `scripts/eval_lewam.py`, `.gitignore`.

## Tests

```bash
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python -m pytest tests
```

## Third-party libraries

`torch`, `stable_worldmodel` 0.1.1 and `stable_pretraining` (pinned by upstream), `hydra-core` / `omegaconf`, `mujoco`, `ogbench`, `robosuite` / `robomimic` / `dexmimicgen`, `h5py` / `hdf5plugin`, and `anygoal` (external clone).

## Further docs

LeWAM notes: [notes/lewam/](../../notes/lewam/). Experiment list: [notes/experiment/lewam-experiment-list.md](../../notes/experiment/lewam-experiment-list.md).

## Known issues

- `pyproject.toml` lists only upstream subpackages; `lewam.trm`, `lewam.diagnose` and `lewam.eval.beam_tree` load only through the editable install.
