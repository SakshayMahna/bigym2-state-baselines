"""Image-free ACT on BiGym 2.0: train on the human demos, score with the official runner.

The network is LeRobot's ACT (CVAE encoder, transformer encoder/decoder, temporal
ensembling), used unmodified through its no-image path. Its inputs are

    observation.state              body state, the 50 numbers every BiGym policy gets
    observation.environment_state  both ball positions, relative to the pelvis (6 numbers)

The ball positions are simulator state, so scores are NOT comparable with the paper's
image-based results and the official runner writes no leaderboard record.

    uv run python state_act.py --steps 5000 --episodes 100
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from lerobot.configs import FeatureType, PolicyFeature
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy

from bigym.loco import make
from bigym.loco.eval import evaluate

TASK = "reach_target_dual"
STATE, ENV, ACTION = "observation.state", "observation.environment_state", "action"
PELVIS = slice(46, 50)  # x, y, z, yaw at the end of the 50-D body state
CHUNK = 32


def ball_positions(env) -> np.ndarray:
    """World positions of the left and right ball, concatenated (6,)."""
    obs = env.inner_env._get_task_privileged_obs()
    return np.concatenate([obs["target_position_left"], obs["target_position_right"]])


def relative_balls(state: np.ndarray, balls: np.ndarray) -> np.ndarray:
    """Ball positions seen from the pelvis: (forward, left, up) for each ball.

    ``state`` is (..., 50) and ``balls`` (6,). Used for both the demos and live
    episodes, so the two cannot drift apart.
    """
    x, y, z, yaw = np.moveaxis(state[..., PELVIS], -1, 0)
    cos, sin = np.cos(yaw), np.sin(yaw)
    parts = []
    for bx, by, bz in balls.reshape(2, 3):
        dx, dy = bx - x, by - y
        parts += [cos * dx + sin * dy, -sin * dx + cos * dy, bz - z]
    return np.stack(parts, axis=-1).astype(np.float32)


def make_env():
    """The official task without cameras (about 50x faster on a Mac)."""
    return make(TASK, camera_keys=())


def load_demos(env, n: int = 60) -> list[dict]:
    """Demos as aligned arrays, and ``env`` switched to the demos' action scaling.

    Demo row t holds observation t and the action that PRODUCED it, so observation
    t is paired with action t + 1.
    """
    loader = make(TASK)  # the demo reader insists on the official cameras
    episodes = loader.load_demo_episodes(n, decode_images=False)
    env.set_action_stats(loader.action_stats["min"], loader.action_stats["max"])
    loader.close()
    demos = []
    for ep in episodes:
        seed = int(np.ravel(ep["seed"])[0])
        env.reset(seed=seed)  # the balls are not in the recording; the seed restores them
        state = np.asarray(ep["low_dim_obs"], np.float32)[:-1]
        demos.append(
            {
                "seed": seed,
                "state": state,
                "env": relative_balls(state, ball_positions(env)),
                "action": np.asarray(ep["action"], np.float32)[1:],
                # exact simulator + controller state at the start, for replay checks
                "start": {k: v for k, v in ep.items() if k.startswith(("init_", "lb_state."))},
            }
        )
    return demos


def build_policy(
    device: str,
    dim: int = 256,
    ff: int = 1024,
    state_dim: int = 50,
    env_dim: int = 6,
    action_dim: int = 20,
) -> ACTPolicy:
    """LeRobot's ACT with the paper's settings, minus the image encoder and frame stack.

    The default is a smaller network for quick runs. The paper uses dim=512 (its
    feed-forward size is not stated; 3200 is the original ACT's). The input and
    output sizes default to reach_target_dual's; other tasks pass their own.
    """
    return ACTPolicy(
        ACTConfig(
            input_features={
                STATE: PolicyFeature(FeatureType.STATE, (state_dim,)),
                ENV: PolicyFeature(FeatureType.ENV, (env_dim,)),
            },
            output_features={ACTION: PolicyFeature(FeatureType.ACTION, (action_dim,))},
            chunk_size=CHUNK,
            n_action_steps=1,
            temporal_ensemble_coeff=0.01,
            dim_model=dim,
            dim_feedforward=ff,
            n_heads=8,
            n_encoder_layers=4,
            n_decoder_layers=1,
            latent_dim=32,
            kl_weight=10.0,
            device=device,
        )
    ).to(device)


def build_batches(demos: list[dict], device: str, stats: dict | None = None) -> tuple[dict, dict]:
    """Every demo frame with its next CHUNK actions, normalised, on ``device``.

    ``stats`` defaults to these demos' own; pass the training stats to build a
    validation set from held-out demos.
    """
    if stats is None:
        stats = {}
        for key in ("state", "env", "action"):
            x = np.concatenate([d[key] for d in demos])
            # Floor on the std as in the original ACT: some channels never move.
            stats[key] = (x.mean(0), np.maximum(x.std(0), 1e-2))
    chunks, pads = [], []
    for d in demos:
        steps = np.arange(len(d["action"]))[:, None] + np.arange(CHUNK)
        last = len(d["action"]) - 1
        chunks.append(d["action"][np.minimum(steps, last)])
        pads.append(steps > last)
    raw = {
        STATE: (np.concatenate([d["state"] for d in demos]), "state"),
        ENV: (np.concatenate([d["env"] for d in demos]), "env"),
        ACTION: (np.concatenate(chunks), "action"),
    }
    data = {
        k: torch.as_tensor((x - stats[s][0]) / stats[s][1], dtype=torch.float32, device=device)
        for k, (x, s) in raw.items()
    }
    data["action_is_pad"] = torch.as_tensor(np.concatenate(pads), device=device)
    return data, stats


@torch.no_grad()
def val_l1(policy, val: dict, batch: int = 1024) -> float:
    """L1 on held-out demos in eval mode (CVAE latent = 0, exactly as at test time)."""
    policy.eval()
    total, n = 0.0, len(val[STATE])
    for i in range(0, n, batch):
        b = {k: v[i : i + batch] for k, v in val.items()}
        total += policy.forward(b)[1]["l1_loss"] * len(b[STATE])
    policy.train()
    return total / n


def train(
    policy,
    data,
    steps: int,
    batch: int = 256,
    lr: float = 1e-4,
    mask: float = 0.2,
    val: dict | None = None,
    on_step=None,
    ema=None,
    ema_decay: float = 0.999,
    cosine: bool = False,
) -> list[dict]:
    """ACT's L1 + KL loss. ``mask`` is the paper's body-state masking probability.

    The pelvis pose is the last 4 state entries on every task (50-D and 56-D).
    ``val`` (from :func:`build_batches` on held-out demos) adds a validation L1 to
    each log line; ``on_step(step)`` runs after every update, e.g. to save checkpoints.

    Optional stabilisers (both off by default, as in the reach runs):
      ``ema``     a copy of ``policy`` (``copy.deepcopy``) kept as an exponential moving
                  average of its weights with ``ema_decay``; validation then scores it.
      ``cosine``  decay the learning rate from ``lr`` to 0 over ``steps``.
    """
    opt = torch.optim.AdamW(policy.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps) if cosine else None
    if ema is not None:
        ema.load_state_dict(policy.state_dict())
        ema_params = [(e, p) for e, p in zip(ema.parameters(), policy.parameters())]
        ema_buffers = [(e, b) for e, b in zip(ema.buffers(), policy.buffers())]
    n, device = len(data[STATE]), data[STATE].device
    body = data[STATE].shape[1] - 4
    policy.train()
    t0, log, history = time.time(), [], []
    for step in range(1, steps + 1):
        idx = torch.randint(n, (batch,), device=device)
        b = {k: v[idx] for k, v in data.items()}
        # Per sample, hide everything but the pelvis pose (0 = the demo mean).
        hide = torch.rand(batch, device=device) < mask
        b[STATE][hide, :body] = 0.0
        loss, parts = policy.forward(b)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if sched is not None:
            sched.step()
        if ema is not None:
            with torch.no_grad():
                for e, p in ema_params:
                    e.lerp_(p, 1.0 - ema_decay)
                for e, b in ema_buffers:
                    e.copy_(b)
        log.append(parts["l1_loss"])
        if step % 500 == 0 or step == steps:
            rate = step / (time.time() - t0)
            v = val_l1(ema if ema is not None else policy, val) if val else float("nan")
            history.append({"step": step, "train_l1": float(np.mean(log[-500:])), "val_l1": v, "kl": parts["kld_loss"]})
            print(
                f"step {step:6d}/{steps} | L1 {history[-1]['train_l1']:.4f} | val L1 {v:.4f} | "
                f"KL {parts['kld_loss']:.4f} | {rate:.1f} steps/s",
                flush=True,
            )
        if on_step is not None:
            on_step(step)
    return history


class LivePolicy:
    """What the official runner calls: one timestep in, one action out."""

    def __init__(self, policy, stats, env, device: str):
        self.policy, self.stats, self.env, self.device = policy, stats, env, device
        policy.eval()

    def reset(self):
        self.policy.reset()

    def _input(self, x, key):
        mean, std = self.stats[key]
        return torch.as_tensor((x - mean) / std, dtype=torch.float32, device=self.device)[None]

    def __call__(self, timestep) -> np.ndarray:
        state = np.asarray(timestep.low_dim_obs, np.float32)
        balls = relative_balls(state, ball_positions(self.env))
        out = self.policy.select_action(
            {STATE: self._input(state, "state"), ENV: self._input(balls, "env")}
        )
        mean, std = self.stats["action"]
        return np.clip(out[0].cpu().numpy() * std + mean, -1.0, 1.0).astype(np.float32)


def load_run(run: Path, env) -> LivePolicy:
    """A saved policy, ready to act in ``env``."""
    saved = torch.load(Path(run) / "policy.pt", map_location="cpu", weights_only=False)
    policy = build_policy("cpu", saved["args"]["dim"], saved["args"]["ff"])
    policy.load_state_dict(saved["model"])
    load_demos(env, 1)  # sets the demos' action scaling
    return LivePolicy(policy, saved["stats"], env, "cpu")


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--steps", type=int, default=5000)
    p.add_argument("--episodes", type=int, default=100, help="official test episodes; 0 only trains")
    p.add_argument("--dim", type=int, default=256, help="512 in the paper")
    p.add_argument("--ff", type=int, default=1024, help="3200 in the original ACT")
    p.add_argument("--seed", type=int, default=0, help="training seed")
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", type=Path, default=Path("runs/quick"))
    args = p.parse_args()
    if args.out.exists():
        p.error(f"{args.out} already exists; pass another --out")
    torch.manual_seed(args.seed)

    env = make_env()
    demos = load_demos(env)
    data, stats = build_batches(demos, args.device)
    policy = build_policy(args.device, args.dim, args.ff)
    print(f"{len(demos)} demos, {len(data[STATE])} frames, "
          f"{sum(x.numel() for x in policy.parameters()) / 1e6:.1f}M parameters, {args.device}")
    t0 = time.time()
    train(policy, data, args.steps)
    train_s = time.time() - t0
    args.out.mkdir(parents=True)
    torch.save({"model": policy.state_dict(), "stats": stats, "args": vars(args)}, args.out / "policy.pt")

    if args.episodes == 0:
        print(f"training {train_s / 60:.1f} min, saved to {args.out}")
        env.close()
        return

    # One action at a time is faster on the CPU than on a GPU.
    live = LivePolicy(policy.to("cpu"), stats, env, "cpu")
    t0 = time.time()
    result = evaluate(live, task_name=TASK, method="state-act", episodes=args.episodes, env=env)
    test_s = time.time() - t0
    result |= {"train_seconds": train_s, "test_seconds": test_s}
    (args.out / "result.json").write_text(json.dumps(result, indent=1, default=str))
    ends = [r["termination"] for r in result["episode_records"]]
    print(f"\nsuccess {result['success_rate']:.0%} over {args.episodes} episodes "
          f"({ {e: ends.count(e) for e in sorted(set(ends))} })")
    print(f"training {train_s / 60:.1f} min, testing {test_s / 60:.1f} min, saved to {args.out}")
    env.close()


if __name__ == "__main__":
    main()
