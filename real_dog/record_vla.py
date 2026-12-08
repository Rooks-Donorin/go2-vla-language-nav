"""Record real-dog VLA demonstrations: front camera + instruction + velocity.

ONE command for the whole session (Windows laptop, Ethernet to the Go2):

    python real_dog\\record_vla.py --iface Ethernet

Then, for each episode:
  1. Type the instruction, e.g.  go to the red ball   (Enter = reuse last)
  2. Press Enter to START, drive the dog to that object with the Unitree
     remote, stop about half a metre in front of it.
  3. Press Enter to STOP. The episode is saved immediately.
  Type q to quit.

This script only LISTENS (state, remote sticks, camera). It never sends a
motion command, so it cannot move the dog by itself.

Saved, at 5 Hz (same as the simulator):
  data/real/episodes/<session>/ep_NNN.npz  frames (JPEG, 320x180), action
      label = measured body velocity 0.2 s later (compensates the dog's
      velocity-tracking lag), normalized like the sim actions; prev_action;
      instruction; pos, yaw, vel, stick, wall-clock time.
  data/real/episodes/<session>/session_log.npz  the velocity of the WHOLE
      session (also between episodes); used by attach_phone_video.py to
      line up a phone video if the camera does not work.

Camera fallback: if the Go2 front camera cannot be read on this laptop, the
script says so and keeps recording everything else. Tape your phone to the
dog's back/handle facing forward, start filming BEFORE the first episode,
and afterwards run real_dog\\attach_phone_video.py (see real_dog/README.md).

Run with --check first: it prints state for 5 s and saves one camera frame
to data/real/camera_test.jpg.
"""

import argparse
import pathlib
import sys
import threading
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'real_dog'))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from go2vla import constants as C  # noqa: E402
from go2vla import episodes as E  # noqa: E402
import go2_io  # noqa: E402


class SessionLogger:
  """5 Hz loop that logs state always, and frames while an episode runs."""

  def __init__(self, state, camera):
    self.state, self.camera = state, camera
    self.lock = threading.Lock()
    self.log = dict(t=[], vel=[], pos=[], yaw=[], stick=[])
    self.episode = None
    self.running = True
    self.thread = threading.Thread(target=self._loop, daemon=True)
    self.thread.start()

  def _loop(self):
    nxt = time.time()
    while self.running:
      nxt += C.CONTROL_DT
      s = self.state.sample()
      now = time.time()
      if s is not None:
        with self.lock:
          for k in ('vel', 'pos', 'yaw', 'stick'):
            self.log[k].append(s[k])
          self.log['t'].append(now)
          if self.episode is not None:
            frame = self.camera.get() if self.camera else None
            ep = self.episode
            ep['t'].append(now)
            for k in ('vel', 'pos', 'yaw', 'stick'):
              ep[k].append(s[k])
            ep['frames'].append(frame)
      time.sleep(max(0.0, nxt - time.time()))

  def start_episode(self):
    with self.lock:
      self.episode = dict(t=[], vel=[], pos=[], yaw=[], stick=[], frames=[])

  def stop_episode(self):
    with self.lock:
      ep, self.episode = self.episode, None
    return ep


def save_episode(ep, path, instruction, has_camera):
  vel = np.asarray(ep['vel'])
  n = len(vel)
  # Label at t = the velocity the dog actually reached 0.2 s later.
  lagged = np.concatenate([vel[1:], vel[-1:]], 0)
  action = C.command_to_action(lagged)
  prev = np.concatenate([[[-1, 0, 0]], action[:-1]], 0).astype(np.float32)
  frames = ep['frames']
  if has_camera:
    # Fill rare missing frames with the previous one.
    last = next((f for f in frames if f is not None), None)
    filled = []
    for f in frames:
      last = f if f is not None else last
      filled.append(last)
    frames = filled
  else:
    frames = []
  E.save_episode(path, frames, action, prev, instruction, 'real',
                 t_wall=np.asarray(ep['t']), vel=vel,
                 pos=np.asarray(ep['pos']), yaw=np.asarray(ep['yaw']),
                 stick=np.asarray(ep['stick']), has_camera=has_camera,
                 n_steps=n, velocity_fixed=True)
  return n


def main():
  p = argparse.ArgumentParser()
  p.add_argument('--iface', default='', help='adapter name, e.g. Ethernet')
  p.add_argument('--out', default=str(ROOT / 'data' / 'real' / 'episodes'))
  p.add_argument('--velocity-frame', choices=['odom', 'body'],
                 default='body', help='frame of SportModeState.velocity '
                 '(body on our Go2, verified against odometry)')
  p.add_argument('--no-camera', action='store_true',
                 help='skip the Go2 camera (phone-video fallback)')
  p.add_argument('--check', action='store_true')
  a = p.parse_args()

  go2_io.init_dds(a.iface)
  state = go2_io.StateListener(a.velocity_frame)
  print('Waiting for SportModeState ...')
  t0 = time.time()
  while state.sample() is None:
    if time.time() - t0 > 10:
      sys.exit('No SportModeState after 10 s: check the cable, the IP '
               '(192.168.123.x) and --iface.')
    time.sleep(0.1)
  print('Dog connected.')

  camera = None
  if not a.no_camera:
    try:
      camera = go2_io.FrontCamera((C.REAL_STORE_W, C.REAL_STORE_H))
      if camera.wait_first():
        print('Front camera OK.')
      else:
        print('!! Front camera gave no frames in 6 s.')
        camera.stop()
        camera = None
    except Exception as e:  # noqa: BLE001
      print(f'!! Front camera failed: {e!r}')
      camera = None
    if camera is None:
      print('!! Continuing WITHOUT the Go2 camera. Use the phone fallback: '
            'tape the phone facing forward on the dog, start filming now, '
            'and run attach_phone_video.py afterwards.')

  if a.check:
    for _ in range(10):
      s = state.sample()
      print(f'pos={np.round(s["pos"], 2)} yaw={s["yaw"]:+.2f} '
            f'vel(body)={np.round(s["vel"], 2)} stick={np.round(s["stick"], 2)}')
      time.sleep(0.5)
    if camera:
      out = ROOT / 'data' / 'real' / 'camera_test.jpg'
      out.parent.mkdir(parents=True, exist_ok=True)
      Image.fromarray(camera.get()).save(out)
      fps = camera.frames / max(1e-6, time.time() - t0)
      print(f'Saved {out} (camera ~{fps:.1f} fps, {camera.errors} errors)')
    print('Check done. Turn the dog to face a different direction and push '
          'the stick forward: vel(body) x must be positive in EVERY heading. '
          'If not, rerun with --velocity-frame odom.')
    return

  session = time.strftime('session_%Y%m%d_%H%M%S')
  folder = pathlib.Path(a.out) / session
  folder.mkdir(parents=True, exist_ok=True)
  logger = SessionLogger(state, camera)
  instruction, n_ep = '', 0
  print('\nTips: drive gently (max ~0.6 m/s), stop ~0.5 m in front of the '
        'object, vary where you start (object ahead, to the left, to the '
        'right, behind you).')
  try:
    while True:
      txt = input(f'\nInstruction [{instruction or "type one"}] '
                  '(Enter = same, q = quit): ').strip()
      if txt.lower() == 'q':
        break
      instruction = txt or instruction
      if not instruction:
        continue
      input('Press Enter to START, then drive ...')
      logger.start_episode()
      print('  recording ... press Enter to STOP')
      input()
      ep = logger.stop_episode()
      if len(ep['t']) < 5:
        print('  too short, discarded')
        continue
      path = folder / f'ep_{n_ep:03d}.npz'
      n = save_episode(ep, path, instruction, camera is not None)
      n_ep += 1
      print(f'  saved {path.name}: {n} steps ({n * C.CONTROL_DT:.1f} s), '
            f'"{instruction}"')
  except KeyboardInterrupt:
    ep = logger.stop_episode()
    if ep and len(ep['t']) >= 5:
      save_episode(ep, folder / f'ep_{n_ep:03d}.npz', instruction,
                   camera is not None)
      n_ep += 1
  logger.running = False
  time.sleep(0.3)
  with logger.lock:
    np.savez_compressed(folder / 'session_log.npz',
                        **{k: np.asarray(v) for k, v in logger.log.items()},
                        has_camera=camera is not None)
  if camera:
    camera.stop()
  print(f'\nSaved {n_ep} episodes to {folder}')


if __name__ == '__main__':
  main()
