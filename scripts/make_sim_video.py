"""Render the simulation demo video: the trained VLA driving the Go2.

Each clip shows a chase camera (left), the dog's front camera with the
VLA's language-grounding heat map (right top), the instruction, and the
commanded velocities.

  python scripts/make_sim_video.py --ckpt runs/vla_main/model.pt \
      --episodes 6 --out docs/videos/sim_demo.mp4
"""

import argparse
import os
import pathlib
import sys

os.environ.setdefault('MUJOCO_GL', 'osmesa' if sys.platform.startswith(
    'linux') else 'glfw')
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

import imageio  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from go2vla import constants as C  # noqa: E402
from go2vla.clip_backbone import ClipBackbone  # noqa: E402
from evaluate_sim import VLAPolicy, make_env  # noqa: E402

W, H = 1280, 720


def font(size):
  for name in ('DejaVuSans-Bold.ttf', 'arialbd.ttf', 'Arial Bold.ttf'):
    try:
      return ImageFont.truetype(name, size)
    except OSError:
      continue
  return ImageFont.load_default()


def heat_overlay(img, sim):
  """Overlay the 7x7 patch-instruction similarity on a camera frame."""
  s = sim.reshape(7, 7)
  s = (s - s.min()) / (s.max() - s.min() + 1e-6)
  heat = Image.fromarray((s * 255).astype(np.uint8)).resize(
      (img.shape[1], img.shape[0]), Image.BILINEAR)
  h = np.asarray(heat, np.float32)[..., None] / 255.0
  color = np.array([255, 60, 0], np.float32)
  out = img.astype(np.float32) * (1 - 0.5 * h) + color * 0.5 * h
  return out.clip(0, 255).astype(np.uint8)


def compose(follow, cam, heat, instruction, cmd, status, title):
  canvas = Image.new('RGB', (W, H), (18, 22, 30))
  canvas.paste(Image.fromarray(follow).resize((800, 450)), (20, 120))
  canvas.paste(Image.fromarray(cam).resize((420, 236)), (840, 120))
  canvas.paste(Image.fromarray(heat).resize((420, 236)), (840, 390))
  d = ImageDraw.Draw(canvas)
  d.text((20, 18), title, font=font(26), fill=(150, 190, 255))
  d.text((20, 62), f'"{instruction}"', font=font(32), fill=(255, 255, 255))
  d.text((840, 96), 'Front camera (VLA input)', font=font(18),
         fill=(200, 200, 200))
  d.text((840, 366), 'Patch-instruction similarity', font=font(18),
         fill=(200, 200, 200))
  y = 600
  for name, v, vmax in (('vx', cmd[0], C.VX_MAX), ('vy', cmd[1], C.VY_MAX),
                        ('wz', cmd[2], C.WZ_MAX)):
    d.text((20, y), f'{name} {v:+.2f}', font=font(20), fill=(220, 220, 220))
    x0, x1 = 150, 650
    mid = (x0 + x1) / 2
    d.rectangle((x0, y + 4, x1, y + 22), outline=(90, 90, 90))
    end = mid + (x1 - mid) * float(np.clip(v / vmax, -1, 1))
    d.rectangle((min(mid, end), y + 5, max(mid, end), y + 21),
                fill=(37, 125, 224))
    y += 34
  d.text((840, 650), status, font=font(28),
         fill=(0, 200, 120) if 'SUCCESS' in status else (240, 200, 60))
  return np.asarray(canvas)


def main():
  p = argparse.ArgumentParser()
  p.add_argument('--ckpt', default=str(ROOT / 'runs' / 'vla_main' / 'model.pt'))
  p.add_argument('--episodes', type=int, default=6)
  p.add_argument('--split', default='seen')
  p.add_argument('--seed', type=int, default=777)
  p.add_argument('--out', default=str(ROOT / 'docs' / 'videos' /
                                      'sim_demo.mp4'))
  p.add_argument('--clip-weights', default=None)
  p.add_argument('--successes', type=int, default=0,
                 help='instead: search seeds and show this many SUCCESSFUL '
                 'episodes (the title says they are selected)')
  a = p.parse_args()
  policy = VLAPolicy(a.ckpt, ClipBackbone(a.clip_weights))
  out = pathlib.Path(a.out)
  out.parent.mkdir(parents=True, exist_ok=True)
  writer = imageio.get_writer(out, fps=C.CONTROL_HZ * 2, quality=7,
                              macro_block_size=8)
  seeds = [a.seed + i for i in range(a.episodes)]
  if a.successes:
    seeds, k = [], 0
    while len(seeds) < a.successes and k < 60:
      env = make_env('seen', a.seed + 100 + k)
      obs, done = env.reset(), False
      while not done:
        act, _ = policy([obs['image']], [obs['instruction']],
                        [obs['prev_action']])
        obs, done, info = env.step(act[0])
      if info['success']:
        seeds.append(a.seed + 100 + k)
        print('found success seed', seeds[-1])
      env.close()
      k += 1
    a.split, a.episodes = 'seen', len(seeds)
  splits = [a.split] * a.episodes
  if a.split == 'mixed':
    splits = (['seen'] * (a.episodes - 2) + ['heldout', 'template'])
  wins = 0
  for i, split in enumerate(splits):
    env = make_env(split, seeds[i])
    obs = env.reset()
    tag = {'seen': 'new room', 'heldout': 'held-out target object',
           'template': 'unseen phrasing'}[split]
    title = f'Go2 VLA (OpenCLIP + action head), episode {i + 1}: {tag}'
    if a.successes:
      title = f'Go2 VLA: selected successful episode {i + 1} (new room)'
    done, status = False, 'walking ...'
    while True:
      act, sim = policy([obs['image']], [obs['instruction']],
                        [obs['prev_action']])
      cmd = C.action_to_command(act[0])
      frame = compose(env.render_follow(800, 450), obs['image'],
                      heat_overlay(obs['image'], sim[0]), obs['instruction'],
                      cmd, status, title)
      # Two video frames per 0.2 s step -> real-time at 10 fps.
      writer.append_data(frame)
      writer.append_data(frame)
      if done:
        break
      obs, done, info = env.step(act[0])
      if done:
        if info['success']:
          status = 'SUCCESS: stopped at the target'
        elif info['t'] >= C.EPISODE_STEPS:
          status = f'FAIL: time out ({info["dist"]:.1f} m away)'
        elif info['closest'] != env.target:
          status = 'FAIL: stopped nearer another object'
        else:
          status = f'FAIL: stopped {info["dist"]:.1f} m away'
    wins += info['success']
    for _ in range(12):
      writer.append_data(frame)
    env.close()
    print(f'episode {i + 1}: {env.instruction!r} -> {status}')
  writer.close()
  print(f'Saved {out} ({wins}/{len(splits)} successes)')


if __name__ == '__main__':
  main()
