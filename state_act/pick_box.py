"""Image-free ACT on BiGym 2.0 pick_box, using the same ACT code as state_act.py.

The network, normalisation, chunking, body-state masking and training loop are
imported unchanged from ``state_act`` (LeRobot's ACT through its no-image path, the
paper's settings). This file only adds what is specific to pick_box: its inputs,
demo loading and practice evaluation.

    observation.state              body state, 56 numbers on this torso-pitch task
                                   (pelvis x, y, z, yaw at the end)
    observation.environment_state  box and counter, seen from the pelvis (11 numbers):
                                     box centre (3)
                                     box tall axis, sign-fixed to point up (3)
                                     cos, sin of 2 x box footprint yaw (2)
                                     counter-top centre (3)

The box is a symmetric cuboid, so its yaw is encoded modulo 180 degrees and its tall
axis up to sign: physically identical boxes get identical inputs.

Box and counter are simulator state, so scores are NOT comparable with the paper's
image-based results (ACT 61 +- 4 on pick_box with three cameras and no object state).

Overfitting guards, since 20k steps did worse than 5k on reach_target_dual:
  * a few demos are held out and their L1 is logged (no CVAE, as at test time)
  * checkpoints can be saved during training and scored separately

    uv run python pick_box.py --steps 1000 --episodes 3 --out runs/pick_box/smoke
    uv run python pick_box.py --steps 10000 --save-every 2500 --out runs/pick_box/short
    uv run python pick_box.py --load runs/pick_box/short/step_5000.pt --episodes 20
"""

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch

from bigym.loco import make
from bigym.loco.eval import is_success
from bigym.loco.eval.protocol import eval_seeds
from bigym.utils.physics_utils import get_colliders
from state_act import ACTION, CHUNK, ENV, STATE, build_batches, build_policy, train

TASK = "pick_box"
ENV_DIM = 11
PRACTICE_SEEDS = 10_000  # disjoint from the demos (< 200) and the official seeds (620000+)


# ----------------------------------------------------------------------------- inputs


def box_qpos_address(env) -> int:
    """Start of the box's free joint (x, y, z, qw, qx, qy, qz) in qpos."""
    inner = env.inner_env
    body = inner.model.body(inner.box.body.name)  # the prop's root body, "box_light/"
    joint = inner.model.body_jntadr[body.id]
    assert inner.model.jnt_type[joint] == 0, "box root body has no free joint"  # mjJNT_FREE
    return int(inner.model.jnt_qposadr[joint])


def counter_top(env) -> np.ndarray:
    """World position of the counter top's centre (static, so computed once)."""
    inner = env.inner_env
    lo, hi = inner._world_aabb(get_colliders(inner.cabinet_base.counter))
    return np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, hi[2]])


def quat_to_mat(q: np.ndarray) -> np.ndarray:
    """(..., 4) wxyz quaternions to (..., 3, 3) rotation matrices."""
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = np.moveaxis(q, -1, 0)
    return np.stack(
        [
            np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
            np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
            np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1),
        ],
        -2,
    )


def env_features(state: np.ndarray, box: np.ndarray, counter: np.ndarray) -> np.ndarray:
    """Box and counter seen from the pelvis.

    ``state`` is (T, S) body state with the pelvis (x, y, z, yaw) in its last 4 entries,
    ``box`` (T, 7) the box's free-joint qpos and ``counter`` (3,). Used for both the
    demos and live episodes, so the two cannot drift apart.
    """
    px, py, pz, yaw = np.moveaxis(state[:, -4:], -1, 0)
    cos, sin = np.cos(yaw), np.sin(yaw)

    def to_pelvis(v, translate):
        dx, dy, dz = v[:, 0], v[:, 1], v[:, 2]
        if translate:
            dx, dy, dz = dx - px, dy - py, dz - pz
        return np.stack([cos * dx + sin * dy, -sin * dx + cos * dy, dz], -1)

    rot = quat_to_mat(box[:, 3:7])
    tall = rot[:, :, 0]  # box x (half-size 0.125 m) is the axis that stands upright
    tall = tall * np.where(tall[:, 2:3] < 0, -1.0, 1.0)
    side = to_pelvis(rot[:, :, 1], False)  # footprint axis (half-size 0.10 m)
    angle = 2 * np.arctan2(side[:, 1], side[:, 0])
    return np.concatenate(
        [
            to_pelvis(box[:, :3], True),
            to_pelvis(tall, False),
            np.stack([np.cos(angle), np.sin(angle)], -1),
            to_pelvis(np.broadcast_to(counter, box[:, :3].shape), True),
        ],
        -1,
    ).astype(np.float32)


# ----------------------------------------------------------------------------- data


def make_env():
    """The official task without cameras (much faster)."""
    return make(TASK, camera_keys=())


def load_demos(env, n: int = 60) -> list[dict]:
    """Demos as aligned arrays, and ``env`` switched to the demos' action scaling.

    Demo row t holds observation t and the action that PRODUCED it, so observation
    t is paired with action t + 1 (as in state_act). The box pose of every frame
    comes from the recorded full qpos.
    """
    loader = make(TASK)  # the demo reader insists on the official cameras
    episodes = loader.load_demo_episodes(n, decode_images=False)
    env.set_action_stats(loader.action_stats["min"], loader.action_stats["max"])
    loader.close()
    adr, counter = box_qpos_address(env), counter_top(env)
    demos = []
    for ep in episodes:
        state = np.asarray(ep["low_dim_obs"], np.float32)
        qpos = np.asarray(ep["full_qpos"], np.float64)
        assert qpos.shape[1] == env.inner_env.model.nq, "demo qpos layout differs from the env"
        demos.append(
            {
                "seed": int(np.ravel(ep["seed"])[0]),
                "state": state[:-1],
                "env": env_features(state, qpos[:, adr : adr + 7], counter)[:-1],
                "action": np.asarray(ep["action"], np.float32)[1:],
                "qpos": qpos,
                "start": {k: v for k, v in ep.items() if k.startswith(("init_", "lb_state."))},
            }
        )
    return demos


def split(demos: list[dict], n_val: int, seed: int = 0) -> tuple[list[dict], list[dict]]:
    """Hold out ``n_val`` whole demos for validation (fixed by ``seed``)."""
    val = set(np.random.default_rng(seed).permutation(len(demos))[:n_val].tolist())
    return [d for i, d in enumerate(demos) if i not in val], [d for i, d in enumerate(demos) if i in val]


# ----------------------------------------------------------------------------- evaluation


class LivePolicy:
    """One timestep in, one action out (state_act.LivePolicy with box inputs)."""

    def __init__(self, policy, stats, env, device: str = "cpu"):
        self.policy, self.stats, self.env, self.device = policy, stats, env, device
        self.adr, self.counter = box_qpos_address(env), counter_top(env)
        policy.eval()

    def reset(self):
        self.policy.reset()

    def _input(self, x, key):
        mean, std = self.stats[key]
        return torch.as_tensor((x - mean) / std, dtype=torch.float32, device=self.device)[None]

    @torch.no_grad()
    def __call__(self, timestep) -> np.ndarray:
        state = np.asarray(timestep.low_dim_obs, np.float32)
        box = self.env.inner_env.data.qpos[self.adr : self.adr + 7][None]
        feats = env_features(state[None], box, self.counter)[0]
        out = self.policy.select_action({STATE: self._input(state, "state"), ENV: self._input(feats, "env")})
        mean, std = self.stats["action"]
        return np.clip(out[0].cpu().numpy() * std + mean, -1.0, 1.0).astype(np.float32)


def practice(live: LivePolicy, env, episodes: int, video: Path | None = None) -> list[dict]:
    """Score on practice seeds; record how high the box got and where it ended."""
    adr, counter = live.adr, live.counter
    rows = []
    for i in range(episodes):
        seed = PRACTICE_SEEDS + i
        live.reset()
        ts, t, lifted, frames = env.reset(seed=seed), 0, 0.0, []
        z0 = float(env.inner_env.data.qpos[adr + 2])
        while not ts.last():
            ts = env.step(live(ts))
            t += 1
            lifted = max(lifted, float(env.inner_env.data.qpos[adr + 2]) - z0)
            if video is not None and i == 0 and t % 2:
                frames.append(env.render())
        box = env.inner_env.data.qpos[adr : adr + 3]
        r = {
            "seed": seed,
            "success": bool(is_success(env)),
            "fell": bool(env.episode_fell()),
            "steps": t,
            "max_lift_cm": round(100 * lifted, 1),
            "box_to_counter_xy_cm": round(100 * float(np.linalg.norm(box[:2] - counter[:2])), 1),
            "box_above_counter_cm": round(100 * float(box[2] - counter[2]), 1),
        }
        rows.append(r)
        print(f"  seed {seed}: {'SUCCESS' if r['success'] else 'fail'} in {t} steps | fell {r['fell']} | "
              f"lifted {r['max_lift_cm']} cm | box {r['box_to_counter_xy_cm']} cm from counter centre", flush=True)
        if frames:
            import imageio

            with imageio.get_writer(video, fps=25, macro_block_size=2) as w:
                for f in frames:
                    w.append_data(f)
    return rows


def summarise(rows: list[dict]) -> dict:
    return {
        "episodes": len(rows),
        "success_rate": sum(r["success"] for r in rows) / len(rows),
        "falls": sum(r["fell"] for r in rows),
        "lifted_over_5cm": sum(r["max_lift_cm"] > 5 for r in rows),
    }


def official(live: LivePolicy, env, shard: int, shards: int, episodes: int = 100) -> list[dict]:
    """One shard of BiGym 2.0's official evaluation block.

    The seeds are the official ones (``eval_seeds``: 620000 + i) and every episode runs
    exactly as in ``bigym.loco.eval.evaluate``: policy reset, seeded env reset, step until
    the episode ends, then ``is_success``, ``episode_fell`` and ``episode_termination``.
    Shards split the seeds round-robin so several processes can run in parallel; merge
    them with ``--merge``.
    """
    rows = []
    for index, seed in list(enumerate(eval_seeds(episodes)))[shard::shards]:
        live.reset()
        ts, length, reward = env.reset(seed=seed), 0, 0.0
        while not ts.last():
            ts = env.step(live(ts))
            reward += float(ts.reward or 0.0)
            length += 1
        rows.append({"episode": index, "seed": int(seed), "success": int(is_success(env)), "length": length,
                     "reward": reward, "termination": env.episode_termination(), "fell": int(env.episode_fell())})
        print(f"  official seed {seed}: {'SUCCESS' if rows[-1]['success'] else 'fail'} in {length} steps "
              f"({rows[-1]['termination']})", flush=True)
    return rows


def merge_official(checkpoint: Path) -> dict:
    """Combine ``<checkpoint>_official_shard*.json`` into ``<checkpoint>_official.json``."""
    parts = sorted(checkpoint.parent.glob(f"{checkpoint.stem}_official_shard*.json"))
    rows = sorted((r for part in parts for r in json.loads(part.read_text())["rows"]), key=lambda r: r["episode"])
    assert [r["episode"] for r in rows] == list(range(len(rows))), "missing or duplicate episodes"
    ends = [r["termination"] for r in rows]
    result = {
        "task": TASK, "method": "state-act", "checkpoint": str(checkpoint), "seeds": "official (eval_seeds)",
        "episodes": len(rows), "success_rate": sum(r["success"] for r in rows) / len(rows),
        "falls": sum(r["fell"] for r in rows), "terminations": {e: ends.count(e) for e in sorted(set(ends))},
        "mean_success_length": float(np.mean([r["length"] for r in rows if r["success"]] or [np.nan])),
        "rows": rows,
    }
    (checkpoint.parent / f"{checkpoint.stem}_official.json").write_text(json.dumps(result, indent=1))
    return result


def load_checkpoint(path: Path, env) -> LivePolicy:
    saved = torch.load(path, map_location="cpu", weights_only=False)
    a = saved["args"]
    policy = build_policy("cpu", a["dim"], a["ff"], saved["state_dim"], ENV_DIM, saved["action_dim"])
    policy.load_state_dict(saved["model"])
    load_demos(env, 1)  # sets the demos' action scaling
    return LivePolicy(policy, saved["stats"], env)


# ----------------------------------------------------------------------------- main


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--steps", type=int, default=10000)
    p.add_argument("--save-every", type=int, default=0, help="also save step_N.pt every N steps")
    p.add_argument("--episodes", type=int, default=0, help="practice-seed episodes after training")
    p.add_argument("--val-demos", type=int, default=6, help="demos held out for validation L1")
    p.add_argument("--dim", type=int, default=256, help="512 in the paper")
    p.add_argument("--ff", type=int, default=1024, help="3200 in the original ACT")
    p.add_argument("--seed", type=int, default=0, help="training seed")
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", type=Path, default=Path("runs/pick_box/short"))
    p.add_argument("--load", type=Path, help="score a saved checkpoint instead of training")
    p.add_argument("--video", action="store_true", help="record the first practice episode")
    p.add_argument("--ema-decay", type=float, default=0.0, help="keep and use EMA weights (e.g. 0.999); 0 = off")
    p.add_argument("--cosine", action="store_true", help="decay the learning rate to 0 over --steps")
    p.add_argument("--official", action="store_true", help="with --load: score on the 100 official seeds")
    p.add_argument("--shard", default="0/1", help="with --official: run shard k of n (e.g. 2/4)")
    p.add_argument("--merge", action="store_true", help="with --load: merge the official shards")
    args = p.parse_args()
    torch.manual_seed(args.seed)

    if args.load and args.merge:
        r = merge_official(args.load)
        print(json.dumps({k: v for k, v in r.items() if k != "rows"}, indent=1))
        return

    env = make_env()

    if args.load and args.official:
        k, n = map(int, args.shard.split("/"))
        live = load_checkpoint(args.load, env)
        rows = official(live, env, k, n)
        out = args.load.parent / f"{args.load.stem}_official_shard{k}of{n}.json"
        out.write_text(json.dumps({"checkpoint": str(args.load), "shard": args.shard, "rows": rows}, indent=1))
        print(f"shard {args.shard}: {sum(r['success'] for r in rows)}/{len(rows)} succeed, saved {out}")
        env.close()
        return

    if args.load:
        live = load_checkpoint(args.load, env)
        tag = args.load.stem
        rows = practice(live, env, args.episodes, args.load.parent / f"{tag}.mp4" if args.video else None)
        result = summarise(rows) | {"checkpoint": str(args.load), "rows": rows}
        (args.load.parent / f"{tag}_practice.json").write_text(json.dumps(result, indent=1))
        print(json.dumps(summarise(rows)))
        env.close()
        return

    if args.out.exists():
        p.error(f"{args.out} already exists; pass another --out")
    demos = load_demos(env)
    train_demos, val_demos = split(demos, args.val_demos)
    data, stats = build_batches(train_demos, args.device)
    val = build_batches(val_demos, args.device, stats)[0] if val_demos else None
    state_dim, action_dim = data[STATE].shape[1], data[ACTION].shape[2]
    policy = build_policy(args.device, args.dim, args.ff, state_dim, ENV_DIM, action_dim)
    print(
        f"{len(train_demos)} train / {len(val_demos)} val demos, {len(data[STATE])} train frames, "
        f"state {state_dim} + env {ENV_DIM} -> action {action_dim} (chunk {CHUNK}), "
        f"{sum(x.numel() for x in policy.parameters()) / 1e6:.1f}M parameters, {args.device}",
        flush=True,
    )
    args.out.mkdir(parents=True)
    # With --ema-decay, checkpoints, validation and evaluation all use the EMA weights.
    ema = copy.deepcopy(policy) if args.ema_decay else None
    scored = ema if ema is not None else policy

    def save(step, name=None):
        if name is None and not (args.save_every and step % args.save_every == 0):
            return
        torch.save(
            {"model": scored.state_dict(), "stats": stats, "args": vars(args) | {"out": str(args.out)},
             "state_dim": state_dim, "action_dim": action_dim, "step": step, "ema": ema is not None},
            args.out / (name or f"step_{step}.pt"),
        )

    t0 = time.time()
    history = train(policy, data, args.steps, val=val, on_step=save,
                    ema=ema, ema_decay=args.ema_decay or 0.999, cosine=args.cosine)
    train_s = time.time() - t0
    save(args.steps, "policy.pt")
    result = {"task": TASK, "steps": args.steps, "train_seconds": train_s, "history": history,
              "val_seeds": [d["seed"] for d in val_demos], "ema_decay": args.ema_decay, "cosine": args.cosine}
    print(f"training {train_s / 60:.1f} min, saved to {args.out}", flush=True)

    if args.episodes:
        live = LivePolicy(scored.to("cpu"), stats, env)
        t0 = time.time()
        rows = practice(live, env, args.episodes, args.out / "video.mp4" if args.video else None)
        result |= {"practice": summarise(rows), "rows": rows, "test_seconds": time.time() - t0}
        print(json.dumps(result["practice"]))
    (args.out / "result.json").write_text(json.dumps(result, indent=1, default=str))
    env.close()


if __name__ == "__main__":
    main()
