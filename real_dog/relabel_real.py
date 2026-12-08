"""Fix the velocity frame of recorded real episodes and recompute labels.

On our Go2, SportModeState.velocity turned out to be in the BODY frame
already. The first sessions were recorded with the default
--velocity-frame odom, which rotated it by -yaw a second time. That only
looks right when the dog happens to face yaw ~ 0. We detected this by
comparing against the odometry: differentiating the logged position and
rotating it into the body frame matches the "raw = body" interpretation to
~0.05 m/s, and the stored values are off by up to 0.5 m/s.

This script undoes the extra rotation (v_raw = R(yaw) v_stored), stores the
body-frame velocity, and recomputes the action labels exactly as
record_vla.py does (velocity reached 0.2 s later, normalized). It marks
each file so it is never applied twice.

  python real_dog/relabel_real.py data/real/episodes/session_20261208_125053 ...
"""

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from go2vla import constants as C  # noqa: E402
from go2vla import episodes as E  # noqa: E402


def fix_episode(path):
  ep = E.Episode(path)
  d = dict(ep.d)
  if bool(d.get('velocity_fixed', False)):
    print(f'{path}: already fixed')
    return
  v, yaw = d['vel'].astype(np.float64), d['yaw'].astype(np.float64)
  c, s = np.cos(yaw), np.sin(yaw)
  body = v.copy()
  body[:, 0] = c * v[:, 0] - s * v[:, 1]
  body[:, 1] = s * v[:, 0] + c * v[:, 1]
  lagged = np.concatenate([body[1:], body[-1:]], 0)
  action = C.command_to_action(lagged)
  prev = np.concatenate([[[-1, 0, 0]], action[:-1]], 0).astype(np.float32)
  off = d['frame_offsets']
  frames = [d['frames_jpeg'][off[t]:off[t + 1]] for t in range(len(off) - 1)]
  meta = {k: val for k, val in d.items() if k not in (
      'frames_jpeg', 'frame_offsets', 'action', 'prev_action', 'instruction',
      'source', 'vel')}
  meta['velocity_fixed'] = True
  E.save_episode(path, frames, action, prev, ep.instruction, ep.source,
                 vel=body, **meta)
  print(f'{path.name}: vx range {lagged[:, 0].min():+.2f}..'
        f'{lagged[:, 0].max():+.2f} m/s')


def main():
  for folder in sys.argv[1:]:
    for f in E.list_episodes(folder):
      fix_episode(f)
    log = pathlib.Path(folder) / 'session_log.npz'
    if log.exists():
      z = dict(np.load(log))
      if not bool(z.get('velocity_fixed', False)):
        v, yaw = z['vel'], z['yaw']
        c, s = np.cos(yaw), np.sin(yaw)
        vx, vy = c * v[:, 0] - s * v[:, 1], s * v[:, 0] + c * v[:, 1]
        z['vel'] = np.stack([vx, vy, v[:, 2]], 1)
        z['velocity_fixed'] = True
        np.savez_compressed(log, **z)


if __name__ == '__main__':
  main()
