# Cup Stacking: how to reproduce our results

This branch (`cup-stacking`) holds everything behind our Cup Stacking submission.
The submission checkpoint is **act_r4 with temporal ensembling**, on Hugging Face as
[`LunLi/act_cup_stacking_r4`](https://huggingface.co/LunLi/act_cup_stacking_r4).

| What | Where |
|---|---|
| Submission checkpoint (TE in the root, `h20/config.json` = re-plan every 20 steps) | [LunLi/act_cup_stacking_r4](https://huggingface.co/LunLi/act_cup_stacking_r4) |
| Baseline before round 4 | [LunLi/act_cup_stacking_r3s](https://huggingface.co/LunLi/act_cup_stacking_r3s) |
| Round 3 data, 284 episodes | [LunLi/cup_stacking_r3](https://huggingface.co/datasets/LunLi/cup_stacking_r3) |
| Round 4 targeted data (pink cup far +x), 114 episodes | [LunLi/cup_stacking_r4far](https://huggingface.co/datasets/LunLi/cup_stacking_r4far) |
| Round 4 training set = r3 + r4far, 398 episodes | [LunLi/cup_stacking_r4](https://huggingface.co/datasets/LunLi/cup_stacking_r4) |
| Our rollout logs (one jsonl per run) | `results/rollout/` |
| State-machine reach probe (±20 cm) | `results/reach/` |

## 0. Setup

- **GPU.** An NVIDIA GPU that runs Isaac Sim 5.1. We used an RTX 4090 (24 GB); a reviewer ran
  steps 1 and 2 on an RTX 5080 (16 GB). We have not measured peak GPU memory, so we cannot say
  whether smaller cards work.
- **uv.** Both install scripts need [uv](https://docs.astral.sh/uv/); install it first.
- **Environments.** Sections 1 and 2 need only the simulator environment: `make install-sim`
  creates `.venv-sim`. The general environment `.venv` (`make install-gen`) is used only in step 3
  (dataset merge, coverage check, training). `make install-gen` stops if `ffmpeg` is missing
  (`sudo apt install ffmpeg`); skip both if you only verify.
- **Shell.** Run the commands in bash from the repository root. We have not tested
  `scripts/sim_env.sh` under zsh.
- **Analysis scripts.** `reach_bands.py` needs numpy, so run it inside `.venv-sim`.
  `summarize_rollouts.py` and `stress_bands.py` use only the standard library and run in any python3.

## 1. Verify the headline number (about 15 minutes per seed on an RTX 4090, 20 on an RTX 5080)

Activate the environment first: `.venv-sim` provides a working `hf`, and a system-wide one may be
missing or broken.

```bash
source scripts/sim_env.sh
hf download LunLi/act_cup_stacking_r4 --local-dir outputs/hf/act_r4
python scripts/rollout.py --task=eval/cup_stacking_eval.py --policy_type=lerobot-act \
  --policy_checkpoint_path=outputs/hf/act_r4 --device=cuda --enable_cameras --headless \
  --eval_rounds=50 --seed=42
```

Expected: `Final success rate: 1.000 [50/50]`. We got 50/50 on seeds 1, 2, 3, 4, 5, 6, 7 and 42.
Simulation is not bit-exact across GPUs and drivers, so one or two episodes may differ.

To run the re-plan-every-20-steps mode, make a second folder with the h20 config, so the download
keeps its temporal-ensembling config (we got 49, 50 and 48 of 50 on seeds 1, 2 and 42):

```bash
cp -r outputs/hf/act_r4 outputs/hf/act_r4_h20
cp outputs/hf/act_r4/h20/config.json outputs/hf/act_r4_h20/config.json
# then run the command above with --policy_checkpoint_path=outputs/hf/act_r4_h20
```

`--policy_action_horizon` cannot switch modes: `rollout.py` refuses any value but 1 for a
temporal-ensembling config.

### About temporal ensembling (TE)

The downloaded checkpoint runs with TE by default; the official command needs no extra flag.

- **What it is.** A built-in option of LeRobot's ACT, set in the checkpoint's `config.json`
  (`n_action_steps=1`, `temporal_ensemble_coeff=0.01`). The policy predicts a chunk at every step and
  executes a weighted average of all predictions for the current step. No code is changed.
- **Why it is allowed.** The spec (p. 2) lets groups modify "rollout parameters", and `rollout.py` uses the
  values stored in the checkpoint (p. 16). Inputs (two cameras, 9-D state) and output (8-D action) are those
  of the rollout contract (section 5.7), and `rollout.py` itself handles TE configs.
- **Do not pass `--policy_action_horizon`.** With a TE config it accepts only 1; any other value (e.g. 20)
  makes `rollout.py` stop with an error before the first episode.
- **Open question.** The leaderboard submission procedure is not announced yet. If graders pass
  `--policy_action_horizon`, submit the h20 config instead (147/150 on seeds 1, 2 and 42).

Summarise every run in `outputs/rollout/`, one line per run:

```bash
python scripts/analysis/summarize_rollouts.py                         # all runs
python scripts/analysis/summarize_rollouts.py --checkpoint act_r4     # outputs/hf/act_r4 only
python scripts/analysis/summarize_rollouts.py --checkpoint act_r4_h20 # the h20 folder only
python scripts/analysis/summarize_rollouts.py results/rollout/*.jsonl # our logs
```

`--checkpoint` matches whole path components, so `act_r4` does not pick up `act_r4_h20`. After the
per-run lines the script prints one total per task and checkpoint; runs of different tasks or
checkpoints are never added together. A total still assumes the runs used the same rollout
settings, so read the per-run lines first. Our logs in `results/rollout/` give 400/400 for act_r4 TE
(seeds 1 to 7 and 42) and 147/150 for act_r4 h20; short and interrupted runs are kept apart in
`results/rollout/short/`.

## 2. Stress tests: inside and beyond the data's coverage

The three files in `eval/` copy `eval/cup_stacking_eval.py` and change only the sampling ranges.

| File | Change from the public eval | Our result, act_r4 TE, seed 42 |
|---|---|---|
| `cup_stacking_stress_pos.py` | cups ±15 cm (public ±10, training ±12) | 47/50 |
| `cup_stacking_stress_pos20.py` | cups ±20 cm, run 100 episodes | 40/100 |
| `cup_stacking_stress_light.py` | intensity 1000–11000, 2000–8000 K | 50/50 |

A failed episode runs to the 20 s limit, so tests with many failures are slow: pos20 took about
65 minutes on an RTX 5080.

```bash
source scripts/sim_env.sh
python scripts/rollout.py --task=eval/cup_stacking_stress_pos20.py --policy_type=lerobot-act \
  --policy_checkpoint_path=outputs/hf/act_r4 --device=cuda --enable_cameras --headless \
  --eval_rounds=100 --seed=42
python scripts/analysis/stress_bands.py $(ls -t outputs/rollout/*.jsonl | head -1)   # newest log
```

`stress_bands.py` groups episodes by the larger cup offset and lists every failure.

The scripted expert's ceiling over the same ±20 cm range (no recording; about 40 minutes on an
RTX 4090, 85 on an RTX 5080):

```bash
source scripts/sim_env.sh   # reach_bands.py needs numpy from .venv-sim
CS_RANGE=0.20 SM_LOG=reach.csv python scripts/datagen/generate.py --task HCIS-CupStacking-SingleArm-v0 \
  --num_envs 1 --num_demos 200 --device cuda --enable_cameras --headless --seed 51
python scripts/analysis/reach_bands.py reach.csv
```

Expected: our run (`results/reach/state_machine_cs_range_0.20_seed51.csv`) succeeded in 186 of 200
episodes; a reviewer got 175/200 on an RTX 5080. The state machine varies more across machines than
the policy does: its phases end when the hand converges, so small differences in the physics change
the timing of every later phase. Expect a gap of around ten episodes here, not one or two. Compare the
shape across offset bands rather than the total: ours succeeded in all 21 episodes up to 12 cm
and in 165 of 179 beyond (92%).

## 3. Rebuild the data and the checkpoint from scratch (about a day on one RTX 4090)

The state machine must run with `--num_envs 1`: its phases end when the hand converges, and the
timeline is shared by all environments.

```bash
source scripts/sim_env.sh
# Round 3 data: 300 attempts, 284 kept. Cups +-12 cm, light 2000-8500 / 2800-6800 K (task cfg).
python scripts/datagen/generate.py --task HCIS-CupStacking-SingleArm-v0 --num_envs 1 --num_demos 300 \
  --device cuda --enable_cameras --headless --record --use_lerobot_recorder \
  --lerobot_dataset_repo_id LunLi/cup_stacking_r3 --seed 12
# Round 4 targeted data: pink cup x offset limited to +5..+12 cm.
CS_PINK_X=0.05,0.12 python scripts/datagen/generate.py --task HCIS-CupStacking-SingleArm-v0 --num_envs 1 \
  --num_demos 120 --device cuda --enable_cameras --headless --record --use_lerobot_recorder \
  --lerobot_dataset_repo_id LunLi/cup_stacking_r4far --seed 21
```

Merge r3 and r4far into r4 (training venv):

```python
from pathlib import Path
from lerobot.datasets.aggregate import aggregate_datasets
aggregate_datasets(["LunLi/cup_stacking_r3", "LunLi/cup_stacking_r4far"], "LunLi/cup_stacking_r4",
                   roots=[Path("datasets/LunLi/cup_stacking_r3"), Path("datasets/LunLi/cup_stacking_r4far")],
                   aggr_root=Path("datasets/LunLi/cup_stacking_r4"))
```

Coverage check against our specs (`my_specs/`):

```bash
uv run python scripts/store.py ingest --dataset datasets/LunLi/cup_stacking_r4
uv run python scripts/store.py verify --store stores/cup_stacking_r4 --spec my_specs/object_pose.ttl my_specs/image_augmentation.ttl
```

Training: three stages, batch 32. Stages 2 and 3 use `scripts/train_stale_aug.py`, which wraps
`lerobot-train` and replaces the images of the first 3 frames of an episode, with probability 0.05,
by images from another episode (see the next section for why).

```bash
source .venv/bin/activate
lerobot-train --dataset.repo_id=LunLi/cup_stacking_r3 --dataset.root=datasets/LunLi/cup_stacking_r3 \
  --policy.type=act --policy.device=cuda --policy.chunk_size=100 --policy.n_action_steps=100 \
  --policy.push_to_hub=false --batch_size=32 --num_workers=8 --steps=50000 --save_freq=10000 \
  --output_dir=outputs/train/act_r3 --job_name=act_r3
STALE_P=0.05 STALE_FRAMES=3 python scripts/train_stale_aug.py \
  --policy.path=outputs/train/act_r3/checkpoints/last/pretrained_model \
  --dataset.repo_id=LunLi/cup_stacking_r3 --dataset.root=datasets/LunLi/cup_stacking_r3 \
  --policy.push_to_hub=false --batch_size=32 --num_workers=8 --steps=20000 --save_freq=10000 \
  --output_dir=outputs/train/act_r3s --job_name=act_r3s
STALE_P=0.05 STALE_FRAMES=3 python scripts/train_stale_aug.py \
  --policy.path=outputs/train/act_r3s/checkpoints/last/pretrained_model \
  --dataset.repo_id=LunLi/cup_stacking_r4 --dataset.root=datasets/LunLi/cup_stacking_r4 \
  --policy.push_to_hub=false --batch_size=32 --num_workers=8 --steps=20000 --save_freq=10000 \
  --output_dir=outputs/train/act_r4 --job_name=act_r4
```

For temporal ensembling, copy `checkpoints/last/pretrained_model` and set `"n_action_steps": 1` and
`"temporal_ensemble_coeff": 0.01` in its `config.json`.

## 4. What changed in the code, and why

| File | Change | Why |
|---|---|---|
| `packages/simulator/.../state_machine/cup_stacking.py` | Phases end when the hand is within a tolerance of its target (with a minimum and a maximum length); a separate open-in-place phase; release height computed from the measured grasp offset; success check matches the graded one (±2 cm, 8–10 cm above) | Fixed-length phases left the arm still for 40–60 frames before the gripper closed, so the policy could not tell when to close and hovered (round 2: 1/50). The shipped release pressed the cup into the stack and it slid off. |
| `packages/simulator/.../cup_stacking_env_cfg.py` | Cup positions centred as in the eval file; cups ±12 cm and light 2000–8500 / 2800–6800 K, i.e. the eval ranges plus a margin; env vars `CS_RANGE` and `CS_PINK_X` | Cover the public eval ranges with a margin; targeted collection for round 4 and the reach probe. |
| `scripts/train_stale_aug.py` | Stale-frame augmentation | `scripts/rollout.py` hands the policy the previous episode's last camera frame for the first 2 steps after a reset. Trained on clean frames, act_r3 acted on that stale image and closed early: 14/50; 43/50 when we skipped those frames. Augmenting instead of changing the rollout keeps the official evaluation untouched: act_r3s 47/50. |
| `scripts/datagen/generate.py` | `DART_SIGMA` (noise-injected demonstrations with clean labels, Laskey et al. 2017) and `SM_LOG` (per-episode csv of cup positions and success) | DART ablation (act_r5, not submitted); reach probe. |
| `eval/cup_stacking_stress_*.py` | Stress-test eval files | Within vs beyond coverage, report section 6.3. |
| `scripts/analysis/*.py` | Summaries by seed, by offset band and by lighting band, with Wilson 95% intervals | Numbers in the report. |
