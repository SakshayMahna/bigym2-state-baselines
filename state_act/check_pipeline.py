"""Checks that do not need a trained policy. Run before trusting any score."""

import mujoco
import numpy as np

from bigym.loco.eval import is_success
from state_act import ACTION, CHUNK, ENV, STATE, ball_positions, build_batches, build_policy, load_demos, make_env, relative_balls

env = make_env()
demos = load_demos(env, 10)



def restore(start):
    """Put the simulator and the walking controller in a demo's exact start state.

    A seeded reset alone starts up to 0.01 rad away, enough to fail half the replays.
    """
    model, data = env.inner_env.model, env.inner_env.data
    for name in ("qpos", "qvel", "ctrl"):
        getattr(data, name)[:] = start[f"init_{name}"]
    mujoco.mj_forward(model, data)
    data.qacc_warmstart[:] = start["init_qacc_warmstart"]
    env.set_lowerbody_state({k.removeprefix("lb_state."): np.asarray(v) for k, v in start.items() if k.startswith("lb_state.")})


# 1. Demo actions replayed through OUR env and action scaling must succeed, and the
#    inputs computed live must equal the inputs computed from the recording.
wins, gap = 0, 0.0
for d in demos:
    env.reset(seed=d["seed"])
    restore(d["start"])
    for t, action in enumerate(d["action"]):
        ts = env.step(action)
        if ts.last():
            break
        live = np.asarray(ts.low_dim_obs, np.float32)
        gap = max(gap, np.abs(relative_balls(live, ball_positions(env)) - d["env"][t + 1]).max())
    wins += is_success(env)
print(f"1. demo replay: {wins}/{len(demos)} succeed, live vs recorded ball input differs by at most {gap * 1000:.3f} mm")
assert wins == len(demos) and gap < 1e-4

# 2. The relative position must agree with the simulator's own pelvis pose.
d, data = demos[0], env.inner_env.data
state = np.asarray(env.reset(seed=d["seed"]).low_dim_obs)
pelvis = next(data.body(i) for i in range(env.inner_env.model.nbody) if env.inner_env.model.body(i).name.endswith("pelvis"))
print(f"2. pelvis in the observation {state[46:49].round(3)} vs simulator {pelvis.xpos.round(3)}")
assert np.abs(state[46:49] - pelvis.xpos).max() < 0.02

# 3. Every ACT module gets a gradient, and the network really uses the balls.
#    Exception: ACT's decoder starts from all-zero tokens, so at initialisation the first
#    decoder layer's self-attention weights have nothing to act on. The original does the same.
ZERO_INPUT = {f"model.decoder.layers.0.{n}" for n in ("self_attn.in_proj_weight", "self_attn.out_proj.weight", "norm1.weight")}
batch, _ = build_batches(demos, "cpu")
b = {k: v[:64] for k, v in batch.items()}
policy = build_policy("cpu")
policy.train()
policy.forward(b)[0].backward()
dead = [n for n, p in policy.named_parameters() if p.grad is None or p.grad.abs().sum() == 0]
dead = [n for n in dead if n not in ZERO_INPUT]
print(f"3. modules: {sorted({n.split('.')[1] for n, _ in policy.named_parameters()})}\n   unexpected parameters without gradient: {dead or 'none'}")
assert not dead
policy.eval()
a = policy.predict_action_chunk({STATE: b[STATE], ENV: b[ENV]})
c = policy.predict_action_chunk({STATE: b[STATE], ENV: b[ENV] + 1})
assert a.shape == (64, CHUNK, 20) and (a - c).abs().max() > 1e-4
print("all checks passed")
env.close()
