"""OPTIONAL: let the trained VLA drive the real Go2 (closed loop).

    python real_dog\\run_vla.py --iface Ethernet --ckpt runs\\vla_main\\model.pt --instruction "go to the red ball"

Each 0.2 s: grab a front-camera frame -> CLIP -> VLA head -> Move(vx,vy,wz).

SAFETY (read before running):
  * Clear 2 m around the dog; a second person holds the Unitree remote.
  * Speeds are scaled by --speed-scale (default 0.5 -> max 0.3 m/s forward,
    0.4 rad/s turn). The run stops after --max-seconds (default 25 s), when
    the model says "stop" for 3 steps, or on Ctrl+C. Every exit path calls
    StopMove().
  * --dry-run prints the commands without sending anything (do this first).
Every run is also saved as an episode (frames + VLA actions) under
data/real/vla_runs/ so it can be shown in the video/report.
"""

import argparse
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'real_dog'))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from go2vla import constants as C  # noqa: E402
from go2vla import episodes as E  # noqa: E402
from go2vla import model as M  # noqa: E402
from go2vla.clip_backbone import ClipBackbone  # noqa: E402
import go2_io  # noqa: E402


def main():
  p = argparse.ArgumentParser()
  p.add_argument('--iface', default='')
  p.add_argument('--ckpt', default=str(ROOT / 'runs' / 'vla_main' / 'model.pt'))
  p.add_argument('--instruction', required=True)
  p.add_argument('--speed-scale', type=float, default=0.5)
  p.add_argument('--max-seconds', type=float, default=25)
  p.add_argument('--dry-run', action='store_true')
  p.add_argument('--clip-weights', default=None)
  a = p.parse_args()

  head, _ = M.load(a.ckpt)
  clip = ClipBackbone(a.clip_weights)
  text = torch.from_numpy(clip.encode_texts([a.instruction]))
  go2_io.init_dds(a.iface)
  camera = go2_io.FrontCamera((C.REAL_STORE_W, C.REAL_STORE_H))
  if not camera.wait_first():
    sys.exit('No camera frames: closed-loop VLA needs the Go2 camera.')
  sport = None
  if not a.dry_run:
    from unitree_sdk2py.go2.sport.sport_client import SportClient
    sport = SportClient()
    sport.SetTimeout(10.0)
    sport.Init()

  prev = np.array([-1, 0, 0], np.float32)
  frames, acts, prevs, stops = [], [], [], 0
  t0 = time.time()
  nxt = t0
  try:
    while time.time() - t0 < a.max_seconds:
      nxt += C.CONTROL_DT
      img = camera.get()
      if img is None:
        print('camera stalled -> stop')
        break
      cls, patches = clip.encode_images([img])
      with torch.no_grad():
        chunk, _ = head(torch.from_numpy(cls), torch.from_numpy(patches),
                        text, torch.from_numpy(prev[None]))
      act = M.decide(chunk, head.mode_logits)[0][0]
      cmd = C.action_to_command(act) * a.speed_scale
      frames.append(img)
      acts.append(act)
      prevs.append(prev)
      prev = act.astype(np.float32)
      is_stop = cmd[0] < 0.03 and abs(cmd[2]) < 0.05
      stops = stops + 1 if is_stop else 0
      print(f't={time.time() - t0:5.1f}s vx={cmd[0]:+.2f} vy={cmd[1]:+.2f} '
            f'wz={cmd[2]:+.2f}')
      if sport is not None:
        sport.Move(float(cmd[0]), float(cmd[1]), float(cmd[2]))
      if stops >= 3:
        print('VLA says: arrived (stop).')
        break
      time.sleep(max(0.0, nxt - time.time()))
  except KeyboardInterrupt:
    print('Ctrl+C')
  finally:
    if sport is not None:
      sport.StopMove()
    camera.stop()
  out = ROOT / 'data' / 'real' / 'vla_runs' / time.strftime(
      'ep_vla_%Y%m%d_%H%M%S.npz')
  if frames:
    E.save_episode(out, frames, acts, prevs, a.instruction, 'real_vla',
                   speed_scale=a.speed_scale)
    print(f'Saved {out}')


if __name__ == '__main__':
  main()
