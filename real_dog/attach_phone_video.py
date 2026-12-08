"""Camera FALLBACK: add frames from a phone video to camera-less episodes.

If the Go2 front camera could not be read, record_vla.py still saves the
instructions, velocities and wall-clock times. Tape a phone to the dog
(landscape, facing forward, roughly where the head camera is), start filming
before the first episode, stop after the last. Then:

    python real_dog\\attach_phone_video.py --session data\\real\\episodes\\session_XXXX --video C:\\path\\phone.mp4

How the video is lined up with the log: the phone image changes a lot when
the dog walks or turns and very little when it stands still. We compute that
"motion energy" from the video and slide it along the dog's measured speed
from session_log.npz until they match best (cross-correlation). Use
--offset SECONDS to override (video time at which the log started).
Then every episode step gets the video frame at its timestamp.
"""

import argparse
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from go2vla import constants as C  # noqa: E402
from go2vla import episodes as E  # noqa: E402


def video_motion(path, rate=C.CONTROL_HZ):
  cap = cv2.VideoCapture(str(path))
  fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
  energy, prev, i = [], None, 0
  while True:
    ok, frame = cap.read()
    if not ok:
      break
    small = cv2.cvtColor(cv2.resize(frame, (64, 36)), cv2.COLOR_BGR2GRAY)
    small = small.astype(np.float32)
    energy.append(0.0 if prev is None else float(np.abs(small - prev).mean()))
    prev = small
    i += 1
  cap.release()
  energy = np.array(energy)
  t = np.arange(len(energy)) / fps
  grid = np.arange(0, t[-1], 1.0 / rate)
  return np.interp(grid, t, energy), fps, t[-1]


def find_offset(log_t, log_speed, vid_energy, rate=C.CONTROL_HZ):
  """Return video time (s) at which log_t[0] happened."""
  grid = np.arange(0, log_t[-1] - log_t[0], 1.0 / rate)
  s = np.interp(grid, log_t - log_t[0], log_speed)
  z = lambda x: (x - x.mean()) / (x.std() + 1e-8)  # noqa: E731
  s, v = z(s), z(vid_energy)
  best, best_lag = -np.inf, 0
  for lag in range(-len(s) + 10, len(v) - 10):
    a0, b0 = max(0, -lag), max(0, lag)
    n = min(len(s) - a0, len(v) - b0)
    if n < 25:
      continue
    c = float(np.dot(s[a0:a0 + n], v[b0:b0 + n]) / n)
    if c > best:
      best, best_lag = c, lag
  return best_lag / rate, best


def main():
  p = argparse.ArgumentParser()
  p.add_argument('--session', required=True)
  p.add_argument('--video', required=True)
  p.add_argument('--offset', type=float, default=None)
  a = p.parse_args()
  folder = pathlib.Path(a.session)
  log = np.load(folder / 'session_log.npz')
  vel = log['vel']
  speed = np.abs(vel[:, 0]) + np.abs(vel[:, 1]) + 0.5 * np.abs(vel[:, 2])
  if a.offset is None:
    print('Computing video motion energy ...')
    energy, fps, dur = video_motion(a.video)
    offset, score = find_offset(log['t'], speed, energy)
    print(f'Best alignment: log start = video {offset:.1f} s '
          f'(correlation {score:.2f}; > 0.3 is a good match)')
  else:
    offset = a.offset
  cap = cv2.VideoCapture(a.video)
  for f in E.list_episodes(folder):
    ep = E.Episode(f)
    d = ep.d
    frames = []
    for tw in d['t_wall']:
      vt = tw - log['t'][0] + offset
      cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, vt) * 1000)
      ok, fr = cap.read()
      if not ok:
        fr = np.zeros((C.REAL_STORE_H, C.REAL_STORE_W, 3), np.uint8)
      fr = cv2.cvtColor(cv2.resize(fr, (C.REAL_STORE_W, C.REAL_STORE_H)),
                        cv2.COLOR_BGR2RGB)
      frames.append(fr)
    meta = {k: v for k, v in d.items() if k not in (
        'frames_jpeg', 'frame_offsets', 'action', 'prev_action',
        'instruction', 'source', 'has_camera')}
    E.save_episode(f, frames, ep.action, ep.prev_action, ep.instruction,
                   'real', has_camera=True, phone_video=True,
                   video_offset=offset, **meta)
    print(f'{f.name}: {len(frames)} frames attached')


if __name__ == '__main__':
  main()
