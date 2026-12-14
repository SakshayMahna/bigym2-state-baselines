"""Record a pick_box checkpoint's first official success and first failure, side by side.

Episodes are replayed from the official result file, so the video shows exactly the
episodes that were scored. A third-person camera covers the side table and the counter.

    uv run --with imageio-ffmpeg python record_pick_box.py runs/pick_box/stable10k/step_10000.pt \
        --out ../docs/pick_box_state_act

writes OUT.mp4 (success | failure) and OUT.gif (the success, 2x speed, for the README).
The GIF needs ffmpeg on the PATH.
"""

import argparse
import json
import subprocess
from pathlib import Path

import imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw

from bigym.loco.eval import is_success
from pick_box import load_checkpoint, make_env

HEIGHT, WIDTH = 480, 640  # the model's offscreen buffer limit


def camera() -> mujoco.MjvCamera:
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [0.55, -0.45, 0.65]  # between the side table and the counter
    cam.distance, cam.azimuth, cam.elevation = 3.4, -150, -28
    return cam


def episode(live, env, renderer, cam, seed: int, label: str) -> tuple[list[np.ndarray], bool, int]:
    live.reset()
    ts, frames, t = env.reset(seed=seed), [], 0
    while not ts.last():
        ts = env.step(live(ts))
        t += 1
        if t % 2:  # 50 Hz control, 25 fps video
            renderer.update_scene(env.inner_env.data, cam)
            img = Image.fromarray(renderer.render())
            ImageDraw.Draw(img).text((14, 12), f"{label}   seed {seed}   {t / 50:4.1f} s", fill="white", font_size=20)
            frames.append(np.asarray(img))
    return frames, bool(is_success(env)), t


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--out", type=Path, required=True, help="output path without extension")
    args = p.parse_args()
    rows = json.loads((args.checkpoint.parent / f"{args.checkpoint.stem}_official.json").read_text())["rows"]

    env = make_env()
    live = load_checkpoint(args.checkpoint, env)
    renderer, cam = mujoco.Renderer(env.inner_env.model, HEIGHT, WIDTH), camera()
    clips = []
    for want, label in ((1, "SUCCESS"), (0, "FAILURE")):
        rec = next(r for r in rows if r["success"] == want)
        frames, ok, t = episode(live, env, renderer, cam, rec["seed"], label)
        print(f"seed {rec['seed']}: replayed {'success' if ok else 'failure'} in {t} steps "
              f"(scored: {'success' if want else 'failure'} in {rec['length']} steps)")
        clips.append(frames)
    env.close()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    success = clips[0]
    length = max(map(len, clips))  # the shorter clip holds its last frame
    clips = [c + [c[-1]] * (length - len(c)) for c in clips]
    with imageio.get_writer(args.out.with_suffix(".mp4"), fps=25, macro_block_size=2, quality=6) as video:
        for pair in zip(*clips):
            video.append_data(np.concatenate(pair, axis=1))
    # The success half only, until it ends: every 5th frame at 10 fps (2x speed), 400 px
    # wide, with a 96-colour palette (about 2 MB).
    seconds = len(success) / 25
    gif_filter = (
        "[0]crop={w}:{h}:0:0,select='not(mod(n\\,5))',setpts=N/(10*TB),scale=400:-1:flags=lanczos,split[a][b];"
        "[a]palettegen=max_colors=96:stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle"
    ).format(w=WIDTH, h=HEIGHT)
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-t", f"{seconds:.1f}", "-i", str(args.out.with_suffix(".mp4")),
         "-filter_complex", gif_filter, "-r", "10", str(args.out.with_suffix(".gif"))],
        check=True,
    )
    print("saved", args.out.with_suffix(".mp4"), "and", args.out.with_suffix(".gif"))


if __name__ == "__main__":
    main()
