"""Collect expert demonstrations in MuJoCo: data/sim/episode_XXXX.npz.

Each episode: random room, 3-4 objects, a random instruction, and the
expert driving the Go2 to the instructed object. To make the student robust
to its own mistakes (behavior cloning's compounding-error problem) we use
DART-style noise injection: in half of the episodes the *executed* action is
the expert action plus Gaussian noise, while the stored *label* is always
the clean expert action, so the data shows how to recover from drift.

Usage:  python scripts/collect_sim_data.py --episodes 320 --workers 4
"""

import argparse
import json
import multiprocessing as mp
import os
import pathlib
import sys

os.environ.setdefault('MUJOCO_GL', 'osmesa' if sys.platform.startswith(
    'linux') else 'glfw')
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from go2vla import episodes  # noqa: E402
from go2vla.env import Go2LangNavEnv  # noqa: E402
from go2vla.expert import expert_action  # noqa: E402


def run_episode(env, noise):
  obs = env.reset()
  frames, labels, prevs, tgt = [], [], [], []
  done, stop_frames = False, 0
  while True:
    label = expert_action(env)
    frames.append(obs['image'])
    labels.append(label)
    prevs.append(obs['prev_action'])
    tgt.append(env.to_body(env.obj_pos[env.target]))
    if done:
      stop_frames += 1
      if stop_frames >= 2:
        break
    act = label.copy()
    if noise > 0 and not np.allclose(label, [-1, 0, 0]):
      act = np.clip(act + env.rng.normal(0, noise, 3), -1, 1)
    obs, done, info = env.step(act)
  return frames, labels, prevs, np.array(tgt, np.float32), info


def worker(args):
  idxs, out, seed = args
  env = Go2LangNavEnv(seed=seed)
  rows = []
  for i in idxs:
    noise = 0.3 if i % 2 else 0.0
    frames, labels, prevs, tgt, info = run_episode(env, noise)
    episodes.save_episode(
        out / f'episode_{i:04d}.npz', frames, labels, prevs,
        env.instruction, 'sim', target='_'.join(env.target),
        objects=np.array(['_'.join(o) for o in env.objects]),
        expert_success=info['success'], noise=noise, target_body=tgt)
    rows.append(dict(episode=i, instruction=env.instruction,
                     target='_'.join(env.target), steps=len(frames),
                     objects=['_'.join(o) for o in env.objects],
                     noise=noise, success=info['success']))
  return rows


def main():
  p = argparse.ArgumentParser()
  p.add_argument('--episodes', type=int, default=320)
  p.add_argument('--workers', type=int, default=4)
  p.add_argument('--out', default=str(ROOT / 'data' / 'sim'))
  a = p.parse_args()
  out = pathlib.Path(a.out)
  out.mkdir(parents=True, exist_ok=True)
  chunks = [(list(range(w, a.episodes, a.workers)), out, 1000 + w)
            for w in range(a.workers)]
  with mp.Pool(a.workers) as pool:
    rows = sum(pool.map(worker, chunks), [])
  rows.sort(key=lambda r: r['episode'])
  (out / 'summary.json').write_text(json.dumps(rows, indent=1))
  n = sum(r['steps'] for r in rows)
  print(f'{len(rows)} episodes, {n} frames, expert success '
        f'{np.mean([r["success"] for r in rows]):.2%}')


if __name__ == '__main__':
  main()
