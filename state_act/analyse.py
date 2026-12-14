"""Score runs on PRACTICE seeds and measure how the failures miss.

Use this while experimenting; keep the official seeds (620000+) for final numbers. The
practice seeds are also disjoint from the demos' (1-199).

    uv run python analyse.py runs/quick runs/long
"""

import json
import sys
from pathlib import Path

import numpy as np

from bigym.const import HandSide
from bigym.loco.eval import is_success
from state_act import ball_positions, load_run, make_env

SEEDS = range(10_000, 10_100)
TOLERANCE = 0.05  # each hand must be within 5 cm of its ball, both for 1 s

for run in map(Path, sys.argv[1:]):
    env = make_env()
    live = load_run(run, env)
    robot = env.inner_env.robot
    rows = []
    for seed in SEEDS:
        live.reset()
        ts, dist = env.reset(seed=seed), []
        balls = ball_positions(env).reshape(2, 3)
        while not ts.last():
            ts = env.step(live(ts))
            hands = [robot.get_hand_pos(side) for side in (HandSide.LEFT, HandSide.RIGHT)]
            dist.append(np.linalg.norm(np.array(hands) - balls, axis=1))
        end = np.median(dist[-100:], axis=0)  # where the hands settle: last 2 s
        rows.append({"seed": seed, "success": bool(is_success(env)), "fell": bool(env.episode_fell()),
                     "left_cm": 100 * end[0], "right_cm": 100 * end[1], "balls": balls.ravel().tolist()})
    env.close()
    (run / "practice.json").write_text(json.dumps(rows, indent=1, default=float))

    fails = [r for r in rows if not r["success"]]
    print(f"\n{run}: {len(rows) - len(fails)}/{len(rows)} succeed on practice seeds, {sum(r['fell'] for r in rows)} falls")
    if fails:
        miss = np.array([[r["left_cm"], r["right_cm"]] for r in fails])
        out = miss > 100 * TOLERANCE
        worst = miss.max(1)
        print(f"  which hand ends outside 5 cm: left only {(out[:, 0] & ~out[:, 1]).sum()}, right only {(~out[:, 0] & out[:, 1]).sum()}, "
              f"both {out.all(1).sum()}, neither (could not hold) {(~out.any(1)).sum()}")
        print(f"  distance of the worse hand: median {np.median(worst):.1f} cm, range {worst.min():.1f}-{worst.max():.1f} cm; "
              f"within 7 cm {(worst < 7).sum()}, 7-10 cm {((worst >= 7) & (worst < 10)).sum()}, over 10 cm {(worst >= 10).sum()}")
