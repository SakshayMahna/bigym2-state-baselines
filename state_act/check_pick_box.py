"""pick_box checks that do not need a trained policy (as check_pipeline.py for reach).

    uv run python check_pick_box.py
"""

import numpy as np

from bigym.loco.demos.kinematic import pose
from bigym.loco.demos.success_hold import restore_engage_state
from bigym.loco.eval import is_success
from pick_box import ENV_DIM, box_qpos_address, counter_top, env_features, load_demos, make_env
from state_act import ACTION, CHUNK, ENV, STATE, build_batches, build_policy

N = 5
env = make_env()
demos = load_demos(env, N)
adr, counter = box_qpos_address(env), counter_top(env)


def restore(d):
    """Put the simulator and the walking controller in a demo's exact start state.

    BiGym2's own restore: unlike the reach check's, it also restores the actuator
    activations (init_act), which the grippers use, so contact replays bit-exactly.
    """
    env.reset(seed=d["seed"])  # the wrapper's own episode state
    restore_engage_state(env.bigym, {"seed": np.array([d["seed"]]), **d["start"]})


# 0. Shapes and the demo lengths that set training and test time.
lengths = [len(d["action"]) for d in demos]
print(f"0. state {demos[0]['state'].shape[1]}, env {demos[0]['env'].shape[1]}, action {demos[0]['action'].shape[1]}; "
      f"demo lengths {lengths} steps ({np.mean(lengths) / 50:.0f} s mean)")
assert demos[0]["env"].shape[1] == ENV_DIM

# 1a. Exact on any machine: pose recorded frames into the simulator and read the box and
#     pelvis back through MuJoCo's body poses, independently of the qpos address we use.
inner = env.inner_env
box_body = inner.model.body(inner.box.body.name).id
pelvis = next(i for i in range(inner.model.nbody) if inner.model.body(i).name.endswith("pelvis"))
box_err = pelvis_err = 0.0
for d in demos:
    env.reset(seed=d["seed"])
    for t in range(0, len(d["state"]), 25):
        pose(inner, d["qpos"][t])
        box_err = max(box_err, float(np.abs(inner.data.xpos[box_body] - d["qpos"][t, adr : adr + 3]).max()))
        pelvis_err = max(pelvis_err, float(np.abs(inner.data.xpos[pelvis] - d["state"][t, -4:-1]).max()))
print(f"1a. posed frames: box position from qpos vs MuJoCo body differs by {box_err:.1e} m, "
      f"pelvis in the observation vs body by {100 * pelvis_err:.2f} cm")
assert box_err < 1e-6 and pelvis_err < 0.02

# 1b. Closed-loop replay of the demo actions. On this machine (arm64) MuJoCo is not
#     bit-identical to the recording machine, so replays drift once contact starts (BiGym2's
#     own latch_step check fails at row 1 here too). Before contact the inputs must match.
wins, early_gap, late_gap = 0, 0.0, 0.0
for d in demos:
    restore(d)
    for t, action in enumerate(d["action"]):
        ts = env.step(action)
        if ts.last() or t + 1 >= len(d["env"]):
            break
        live = env_features(np.asarray(ts.low_dim_obs, np.float32)[None], inner.data.qpos[adr : adr + 7][None], counter)[0]
        g = float(np.abs(live - d["env"][t + 1]).max())
        if t < 300:  # well before the hands reach the box (~step 470)
            early_gap = max(early_gap, g)
        else:
            late_gap = max(late_gap, g)
    ok = is_success(env)
    wins += ok
    print(f"   demo seed {d['seed']}: open-loop replay {'succeeds' if ok else 'fails'} after {t + 1} steps")
print(f"1b. open-loop replay: {wins}/{len(demos)} succeed (informational on arm64); live vs recorded box input "
      f"differs by {early_gap:.1e} before contact, up to {late_gap:.2f} after")
assert early_gap < 1e-3

# 2. The box really moves in the demos: lifted off the table and onto the counter.
for d in demos:
    z = d["qpos"][:, adr + 2]
    end = d["qpos"][-1, adr : adr + 3]
    print(f"   demo seed {d['seed']}: box lifted {100 * (z.max() - z[0]):.0f} cm, ends {100 * (end[2] - counter[2]):.1f} cm "
          f"above the counter top, {100 * np.linalg.norm(end[:2] - counter[:2]):.0f} cm from its centre")
print("2. box trajectories printed above")

# 3. Every ACT module gets a gradient, and the network really uses the box inputs.
ZERO_INPUT = {f"model.decoder.layers.0.{n}" for n in ("self_attn.in_proj_weight", "self_attn.out_proj.weight", "norm1.weight")}
batch, _ = build_batches(demos, "cpu")
b = {k: v[:64] for k, v in batch.items()}
policy = build_policy("cpu", state_dim=b[STATE].shape[1], env_dim=ENV_DIM, action_dim=b[ACTION].shape[2])
policy.train()
policy.forward(b)[0].backward()
dead = [n for n, p in policy.named_parameters() if (p.grad is None or p.grad.abs().sum() == 0) and n not in ZERO_INPUT]
print(f"3. unexpected parameters without gradient: {dead or 'none'}")
assert not dead
policy.eval()
a = policy.predict_action_chunk({STATE: b[STATE], ENV: b[ENV]})
c = policy.predict_action_chunk({STATE: b[STATE], ENV: b[ENV] + 1})
assert a.shape == (64, CHUNK, b[ACTION].shape[2]) and (a - c).abs().max() > 1e-4
print("all checks passed")
env.close()
