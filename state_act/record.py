"""Record a trained policy's first success and first failure, side by side.

    uv run python record.py runs/quick
"""

import json
import sys
from pathlib import Path

import imageio
import numpy as np
from PIL import Image, ImageDraw

from bigym.loco.eval import is_success
from state_act import load_run, make_env

run = Path(sys.argv[1])
env = make_env()
live = load_run(run, env)

if (run / "result.json").exists():
    records = json.loads((run / "result.json").read_text())["episode_records"]
else:  # trained with --episodes 0: use the practice tests of analyse.py
    records = json.loads((run / "practice.json").read_text())
clips = []
for want in (1, 0):
    rec = next((r for r in records if r["success"] == want), None)
    if rec is None:
        continue
    live.reset()
    ts, frames, t = env.reset(seed=rec["seed"]), [], 0
    while not ts.last():
        ts = env.step(live(ts))
        t += 1
        if t % 2:  # 50 Hz control, 25 fps video
            img = Image.fromarray(env.render())
            label = f"seed {rec['seed']}: {'SUCCESS' if want else 'FAILURE'}   {t / 50:.1f} s"
            ImageDraw.Draw(img).text((12, 12), label, fill="white", font_size=max(14, img.height // 22))
            frames.append(np.asarray(img))
    got = is_success(env)
    print(f"seed {rec['seed']}: recorded {'success' if got else 'failure'} in {t / 50:.1f} s, the test had {'success' if want else 'failure'}")
    clips.append(frames)
env.close()

length = max(map(len, clips))  # the shorter clip holds its last frame
clips = [c + [c[-1]] * (length - len(c)) for c in clips]
with imageio.get_writer(run / "video.mp4", fps=25, macro_block_size=2) as video:
    for frames in zip(*clips):
        video.append_data(np.concatenate(frames, axis=1))
print("saved", run / "video.mp4")
