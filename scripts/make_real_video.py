"""Make a video from recorded real-dog episodes for the YouTube upload.

For each episode it shows the Go2 front-camera frame, the instruction, the
command the human driver gave, and the command the VLA predicts from the same
frame and instruction (open loop), plus the grounding heat map.

  python scripts/make_real_video.py --ckpt runs/vla_real_ft/model.pt \
      --episodes data/real/episodes --max-episodes 6 --out docs/videos/real_vla_overlay.mp4
"""

import argparse
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

from go2vla.clip_backbone import ClipBackbone  # noqa: E402,I100
import imageio  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from go2vla import constants as C  # noqa: E402
from go2vla import episodes as E  # noqa: E402
from evaluate_sim import VLAPolicy  # noqa: E402
from make_sim_video import font, heat_overlay  # noqa: E402

W, H = 1280, 720


def bars(d, y, label, cmd, color):
  d.text((40, y), label, font=font(22), fill=color)
  for k, (name, v, vmax) in enumerate((('vx', cmd[0], C.VX_MAX),
                                       ('vy', cmd[1], C.VY_MAX),
                                       ('wz', cmd[2], C.WZ_MAX))):
    yy = y + 32 + 30 * k
    d.text((40, yy), f'{name} {v:+.2f}', font=font(18), fill=(220, 220, 220))
    x0, x1 = 160, 560
    mid = (x0 + x1) / 2
    d.rectangle((x0, yy + 3, x1, yy + 19), outline=(90, 90, 90))
    end = mid + (x1 - mid) * float(np.clip(v / vmax, -1, 1))
    d.rectangle((min(mid, end), yy + 4, max(mid, end), yy + 18), fill=color)


def main():
  p = argparse.ArgumentParser()
  p.add_argument('--ckpt', default=str(ROOT / 'runs' / 'vla_real_ft' /
                                       'model.pt'))
  p.add_argument('--episodes', default=str(ROOT / 'data' / 'real' /
                                           'episodes'))
  p.add_argument('--max-episodes', type=int, default=6)
  p.add_argument('--out', default=str(ROOT / 'docs' / 'videos' /
                                      'real_vla_overlay.mp4'))
  p.add_argument('--clip-weights', default=None)
  a = p.parse_args()
  files = [f for f in E.list_episodes(a.episodes)
           if E.Episode(f).d['frame_offsets'].size > 1]
  if not files:
    sys.exit('No real episodes with frames.')
  pick = np.linspace(0, len(files) - 1,
                     min(a.max_episodes, len(files))).astype(int)
  policy = VLAPolicy(a.ckpt, ClipBackbone(a.clip_weights))
  out = pathlib.Path(a.out)
  out.parent.mkdir(parents=True, exist_ok=True)
  wr = imageio.get_writer(out, fps=C.CONTROL_HZ, quality=7,
                          macro_block_size=8)
  for i in pick:
    ep = E.Episode(files[i])
    frames = ep.frames()
    zeros = [np.zeros(3, np.float32)] * len(frames)
    acts, sims = [], []
    for j in range(0, len(frames), 32):
      a_, s_ = policy(frames[j:j + 32], [ep.instruction] * len(
          frames[j:j + 32]), zeros[j:j + 32])
      acts.append(a_)
      sims.append(s_)
    acts, sims = np.concatenate(acts), np.concatenate(sims)
    for t, img in enumerate(frames):
      c = Image.new('RGB', (W, H), (18, 22, 30))
      c.paste(Image.fromarray(img).resize((560, 315)), (680, 60))
      c.paste(Image.fromarray(heat_overlay(img, sims[t])).resize((560, 315)),
              (680, 390))
      d = ImageDraw.Draw(c)
      d.text((40, 20), 'Real Go2: VLA (open loop) vs. human driver',
             font=font(26), fill=(150, 190, 255))
      d.text((40, 70), f'"{ep.instruction}"', font=font(30),
             fill=(255, 255, 255))
      bars(d, 150, 'Human (remote)', C.action_to_command(ep.action[t]),
           (240, 160, 60))
      bars(d, 330, 'VLA prediction', C.action_to_command(acts[t]),
           (37, 125, 224))
      d.text((40, 660), f'{files[i].parent.name}/{files[i].name}  '
             f't={t * C.CONTROL_DT:.1f}s', font=font(16), fill=(150, 150, 150))
      wr.append_data(np.asarray(c))
  wr.close()
  print('Saved', out)


if __name__ == '__main__':
  main()
