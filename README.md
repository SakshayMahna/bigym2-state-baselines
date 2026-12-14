# BiGym 2.0 state-based baselines

Image-free (state-based) imitation-learning baselines on
[BiGym 2.0](https://github.com/swirl-uk/BiGym2), a benchmark of household
manipulation tasks for a walking Unitree G1 humanoid.

The policies are [LeRobot](https://github.com/huggingface/lerobot)'s
**ACT** (Action Chunking with Transformers), used unmodified through its
no-image path, with the BiGym 2.0 paper's ACT settings. Instead of camera
images, the policy gets the robot's proprioceptive state plus a small vector
of task-object state read from the simulator. Training runs on a laptop
(Apple Silicon, MPS) in minutes instead of GPU-hours.

> **Not comparable with the BiGym 2.0 leaderboard.** The official protocol
> gives policies three 84×84 cameras and no object state. These baselines
> read object poses from the simulator (privileged information) and use no
> cameras, so BiGym 2.0's runner marks them as protocol violations and they
> are reported here only as state-based reference points.

## Baselines

Scored on BiGym 2.0's 100 official evaluation seeds (620000–620099), one
episode each, with the checkpoint fixed in advance (no selection on these seeds).

| Task | Checkpoint | Training | Success (100 official seeds) | Falls |
|---|---|---|---|---|
| `reach_target_dual` | `runs/quick`, 5k steps | 12 min | **54%** | 0 |
| `pick_box` | `runs/pick_box/stable10k`, final (10k steps, EMA + cosine decay) | 25 min | **29%** (95% CI 21–39%) | 0 |

<p align="center">
  <img src="docs/pick_box_state_act.gif" width="400" alt="State-based ACT on pick_box: the G1 squats, squeezes the box off the side table, turns and sets it on the counter">
  <br>
  <sub><code>pick_box</code>, official seed 620000, 2× speed. Success and failure side by side, in real time: <a href="docs/pick_box_state_act.mp4">docs/pick_box_state_act.mp4</a></sub>
</p>

## Repository layout

```
.
├── state_act/              baseline code and result files
│   ├── state_act.py        shared ACT pipeline (+ reach_target_dual task)
│   ├── pick_box.py         pick_box task: inputs, data, practice evaluation
│   ├── check_pipeline.py   checks for reach_target_dual (no policy needed)
│   ├── check_pick_box.py   checks for pick_box (no policy needed)
│   ├── analyse.py          reach_target_dual: score runs on practice seeds
│   ├── record.py           reach_target_dual: record a success and a failure
│   ├── record_pick_box.py  pick_box: record an official success and failure (third-person camera)
│   └── runs/               result JSONs (checkpoints and videos are not versioned)
├── docs/                   README video
├── BiGym2/                 submodule: BiGym 2.0, pinned to db8c137
└── lerobot/                submodule: LeRobot v0.6.1 (7e241bd)
```

`state_act/pyproject.toml` installs both submodules as editable path
dependencies, so the pinned versions are exactly the ones the results were
produced with (MuJoCo 3.8.1, BiGym 2.0 substrate `bigym2-mj381-v1`).

## Setup

```bash
git clone --recursive https://github.com/SakshayMahna/bigym2-state-baselines.git
cd bigym2-state-baselines/state_act
uv sync
```

The demonstrations download from Hugging Face on first use
(`SWIRL-Lab/bigym-g1-native60`, about 300 MB for `reach_target_dual` and
2.5 GB for `pick_box`). To fetch them ahead of time:

```bash
cd ../BiGym2 && uv run bigym-download --task reach_target_dual pick_box
```

Video recording needs `imageio-ffmpeg`, added per run with
`uv run --with imageio-ffmpeg ...`.

## Method

Shared by both tasks (`state_act.py`):

| | |
|---|---|
| Network | LeRobot ACT: CVAE encoder, 4-layer transformer encoder, 1-layer decoder, 8 heads, latent 32, KL weight 10 |
| Width | 256 (feed-forward 1024), 7.4M parameters; the paper uses 512 |
| Action chunk | 32 steps (0.64 s at 50 Hz), replanned every step with temporal ensembling (m = 0.01) |
| Optimiser | AdamW, lr 1e-4, weight decay 1e-4, batch 256 |
| Normalisation | per-channel mean/std from the demonstrations (std floored at 1e-2) |
| Augmentation | body-state masking with p = 0.2 (everything except the pelvis pose hidden), as in the paper |
| Data | the 60 released human VR demonstrations per task; observation t paired with action t+1 |
| Optional | EMA weights (`--ema-decay`) and cosine learning-rate decay (`--cosine`); off unless stated |

### Inputs per task

| Task | Body state | Object state (relative to the pelvis) | Actions |
|---|---|---|---|
| `reach_target_dual` | 50 | both target positions (6) | 20 |
| `pick_box` | 56 (torso-pitch task) | box centre (3), box tall axis sign-fixed to point up (3), cos/sin of 2× box yaw (2), counter-top centre (3) | 21 |

The box is a symmetric cuboid (25 × 20 × 12 cm), so its yaw is encoded
modulo 180° and its tall axis up to sign: physically identical box poses give
identical inputs. Box poses come from each demonstration frame's recorded
`full_qpos` during training, and from the simulator during evaluation, through
the same function.

## Results

**Practice seeds** (10000+) are used for development; they are disjoint from
the demonstration seeds (< 200) and from BiGym 2.0's official evaluation seeds
(620000+). With 20 episodes, a success rate is uncertain by about ±10
percentage points.

### reach_target_dual

Reach both targets, one with each wrist (pinch centre within 5 cm, held for 1 s).

| Run | Steps | Training | Official seeds (100) | Practice seeds (100) |
|---|---|---|---|---|
| `runs/quick` | 5,000 | 12.4 min | **54%** | 64% |
| `runs/long` | 20,000 | about 50 min | not run | 49% |

No falls. Most failures end with the worse hand about 7 cm from its target
(tolerance 5 cm). For reference, BiGym 2.0 reports 30% for image-based ACT on
this task.

### pick_box

Pick up the 3 kg box from the side table, carry it to the counter and set it
down (success: resting on the counter top, released by both grippers).
Episode budget 4,400 steps (88 s); demonstrations take 33 s (median).

`runs/pick_box/short`: 10,000 steps, 25.4 min of training, 54 training and 6
validation demonstrations (91,126 training frames).

| Checkpoint | Train L1 | Validation L1 | Success (20 practice seeds) | Box lifted > 5 cm | Falls |
|---|---|---|---|---|---|
| 2,500 | 0.167 | 0.146 | 10% | 7 | 0 |
| 5,000 | 0.139 | 0.137 | 5% | 6 | 0 |
| 7,500 | 0.124 | 0.133 | **25%** | 14 | 0 |
| 10,000 | 0.114 | 0.131 | 5% | 8 | 0 |

Observations:

- Success varies strongly between checkpoints while validation loss stays
  flat, so validation loss does not select checkpoints here.
- The two main failure modes are grasps that never lift the box, and
  placements too close to the counter edge, after which the box tips off.
- The CVAE's KL term falls to about 1e-4, so the latent carries little
  information (the demonstrations are consistent).

For reference, BiGym 2.0 reports 61 ± 4% for image-based ACT on this task
(width 512, 101k updates, mean of the last five checkpoints at 100 episodes each).

`runs/pick_box/stable10k`: the same run (same steps, training seed,
validation split and practice seeds) with **EMA weights (decay 0.999) and
cosine learning-rate decay** to 0. Checkpoints and evaluation use the EMA
weights. 25.2 min of training.

| Checkpoint | Validation L1 | Success (20 practice seeds) | Never lifted | Lifted, then lost | Short run, same checkpoint |
|---|---|---|---|---|---|
| 2,500 | 0.167 | 0% | 11 | 9 | 10% |
| 5,000 | 0.139 | 30% | 10 | 4 | 5% |
| 7,500 | 0.134 | **40%** | 9 | 3 | 25% |
| 10,000 | 0.133 | 25% | 8 | 7 | 5% |

Over the 5k–10k checkpoints, the stabilised run succeeds in 19/60 episodes
against 7/60 for the short run (two-sided Fisher exact test, p = 0.014).
Training and validation L1 end almost equal (0.131 and 0.133), against
0.114 and 0.131 without the learning-rate decay. Successful episodes take
37–45 s on average. Grasps that never lift the box remain the most common
failure.

**Official seeds** (the baseline): the final 10k checkpoint of
`stable10k`, chosen before scoring, succeeds in **29/100** episodes (95%
Wilson interval 21–39%), consistent with its 25% on the practice seeds. All 71
failures are timeouts with no falls; successful episodes take 41 s on average
(2,045 steps). Result: `runs/pick_box/stable10k/step_10000_official.json`.
The 100 seeds were run in 4 parallel shards using the official runner's
per-episode procedure; seed 620000 gives the same outcome and length (success,
1,780 steps) under `bigym.loco.eval.evaluate` itself.

## Reproducing

```bash
cd state_act

# reach_target_dual
uv run python check_pipeline.py
uv run python state_act.py --steps 5000 --episodes 100 --out runs/quick
uv run python analyse.py runs/quick

# pick_box
uv run python check_pick_box.py
uv run python pick_box.py --steps 10000 --save-every 2500 --out runs/pick_box/short
uv run python pick_box.py --steps 10000 --save-every 2500 --ema-decay 0.999 --cosine --out runs/pick_box/stable10k
uv run python pick_box.py --load runs/pick_box/stable10k/step_7500.pt --episodes 20

# pick_box baseline on the 100 official seeds (4 shards in parallel, then merge)
for k in 0 1 2 3; do
  uv run python pick_box.py --load runs/pick_box/stable10k/step_10000.pt --official --shard $k/4 &
done; wait
uv run python pick_box.py --load runs/pick_box/stable10k/step_10000.pt --merge
uv run --with imageio-ffmpeg python record_pick_box.py runs/pick_box/stable10k/step_10000.pt --out ../docs/pick_box_state_act
```

## Notes

- **Determinism on Apple Silicon.** BiGym 2.0 replays demonstrations
  bit-exactly on the platform they were recorded on. On arm64 macOS, MuJoCo's
  results differ in the last bits from the first step; before contact the
  drift stays below 1 mm, but contact amplifies it, and some open-loop demo
  replays of `pick_box` fail (BiGym 2.0's own `latch_step` check fails at row 1
  here as well). Training is unaffected. Success rates measured on macOS are
  comparable with Linux statistically, not bit for bit. `check_pick_box.py`
  therefore checks the inputs on posed recorded frames, and on replays only
  before contact.
- **Evaluation.** `state_act.py` scores with BiGym 2.0's official runner.
  `pick_box.py` scores practice seeds (10000+) for development and, with
  `--official`, the official seeds using the runner's per-episode procedure,
  split into shards so they can run in parallel.
- **Video.** `record_pick_box.py` replays episodes from the official result
  file; on the same machine the replays reproduce the scored outcomes exactly.
  The GIF is cut from the MP4 with ffmpeg (every 5th frame at 10 fps).

## Acknowledgements

Built on [BiGym 2.0](https://github.com/swirl-uk/BiGym2) (Zhang, Zhu, Chen,
Tuya and James, 2026; Apache-2.0) and
[LeRobot](https://github.com/huggingface/lerobot) (Apache-2.0). The
demonstrations are BiGym 2.0's released dataset. Please cite BiGym 2.0 if you
use these baselines:

```bibtex
@article{zhang2026bigym2,
  title   = {BiGym 2.0: Benchmarking Learned and Agent-Developed Policies for Humanoid Household Manipulation},
  author  = {Zhang, Zexi and Zhu, Zecheng and Chen, Zidong and Tuya, Zulkhuu and James, Stephen},
  journal = {arXiv preprint arXiv:2610.07594},
  year    = {2026}
}
```

## License

Apache-2.0, matching BiGym 2.0 and LeRobot. See [LICENSE](LICENSE).
