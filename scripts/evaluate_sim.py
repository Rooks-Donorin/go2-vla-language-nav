"""Closed-loop evaluation of a trained VLA in MuJoCo.

The VLA drives the Go2 from camera + instruction only. Several environments
run in lock-step so CLIP can process their frames as one batch.

  python scripts/evaluate_sim.py --ckpt runs/vla_main/model.pt \
      --split seen --episodes 100 --out docs/results/eval_vla_main_seen.json

Splits:
  seen       targets and sentence templates seen in training (new rooms)
  heldout    target objects never used as targets in training
             (yellow cylinder, blue ball) -> compositional generalization
  template   unseen sentence templates ("can you approach the ...")
Metrics: success rate, SPL (success weighted by path length), final
distance, episode length, wrong-object rate.
"""

import argparse
import json
import os
import pathlib
import sys
import time

os.environ.setdefault('MUJOCO_GL', 'osmesa' if sys.platform.startswith(
    'linux') else 'glfw')
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from go2vla import constants as C  # noqa: E402
from go2vla import model as M  # noqa: E402
from go2vla.clip_backbone import ClipBackbone  # noqa: E402
from go2vla.env import Go2LangNavEnv  # noqa: E402


def make_env(split, seed):
  return Go2LangNavEnv(seed=seed, heldout=(split == 'heldout'),
                       heldout_template=(split == 'template'))


class VLAPolicy:

  def __init__(self, ckpt, clip):
    self.head, _ = M.load(ckpt)
    self.clip = clip
    self._text_cache = {}

  def text(self, instructions):
    new = [s for s in set(instructions) if s not in self._text_cache]
    if new:
      for s, e in zip(new, self.clip.encode_texts(new)):
        self._text_cache[s] = e
    return torch.from_numpy(np.stack([self._text_cache[s]
                                      for s in instructions]))

  def __call__(self, images, instructions, prev):
    cls, patches = self.clip.encode_images(images)
    with torch.no_grad():
      chunk, sim = self.head(torch.from_numpy(cls), torch.from_numpy(patches),
                             self.text(instructions),
                             torch.from_numpy(np.stack(prev)))
    act, _ = M.decide(chunk, self.head.mode_logits)
    return act, sim.numpy()


def run(policy, split, episodes, n_par=8, seed=12345, keep_traj=12):
  envs = [make_env(split, seed + i) for i in range(n_par)]
  results, started = [], 0
  active = []
  for env in envs:
    if started < episodes:
      active.append([env, env.reset(), [env.position()], started])
      started += 1
  while active:
    images = [a[1]['image'] for a in active]
    instr = [a[1]['instruction'] for a in active]
    prev = [a[1]['prev_action'] for a in active]
    actions, _ = policy(images, instr, prev)
    still = []
    for a, act in zip(active, actions):
      env = a[0]
      obs, done, info = env.step(act)
      a[1] = obs
      a[2].append(env.position())
      if done:
        best = max(env.start_dist - C.STOP_RADIUS, 1e-3)
        spl = float(info['success']) * best / max(info['path_length'], best)
        r = dict(episode=a[3], instruction=env.instruction,
                 target='_'.join(env.target), success=info['success'],
                 spl=spl, final_dist=info['dist'], steps=info['t'],
                 wrong_object=bool(env.stopped_steps >= 3 and
                                   info['closest'] != env.target and
                                   min(np.linalg.norm(p - env.position())
                                       for p in env.obj_pos.values()) <
                                   C.SUCCESS_RADIUS),
                 timeout=info['t'] >= C.EPISODE_STEPS)
        if a[3] < keep_traj:
          r['traj'] = np.array(a[2]).round(3).tolist()
          r['objects'] = {'_'.join(o): p.round(3).tolist()
                          for o, p in env.obj_pos.items()}
        results.append(r)
        if started < episodes:
          a[1] = env.reset()
          a[2] = [env.position()]
          a[3] = started
          started += 1
          still.append(a)
      else:
        still.append(a)
    active = still
  results.sort(key=lambda r: r['episode'])
  return results


def summarize(results):
  s = lambda k: float(np.mean([r[k] for r in results]))  # noqa: E731
  succ = [r['success'] for r in results]
  n = len(succ)
  p = np.mean(succ)
  return dict(episodes=n, success=float(p),
              success_ci95=float(1.96 * np.sqrt(p * (1 - p) / max(n, 1))),
              spl=s('spl'), final_dist=s('final_dist'), steps=s('steps'),
              wrong_object=s('wrong_object'), timeout=s('timeout'))


def main():
  p = argparse.ArgumentParser()
  p.add_argument('--ckpt', default=str(ROOT / 'runs' / 'vla_main' / 'model.pt'))
  p.add_argument('--split', default='seen',
                 choices=['seen', 'heldout', 'template'])
  p.add_argument('--episodes', type=int, default=100)
  p.add_argument('--parallel', type=int, default=10)
  p.add_argument('--out', default=None)
  p.add_argument('--clip-weights', default=None)
  a = p.parse_args()
  t0 = time.time()
  policy = VLAPolicy(a.ckpt, ClipBackbone(a.clip_weights))
  results = run(policy, a.split, a.episodes, a.parallel)
  summary = summarize(results)
  summary.update(ckpt=str(a.ckpt), split=a.split,
                 minutes=(time.time() - t0) / 60)
  print(json.dumps(summary, indent=1))
  out = pathlib.Path(a.out or ROOT / 'docs' / 'results' /
                     f'eval_{pathlib.Path(a.ckpt).parent.name}_{a.split}.json')
  out.parent.mkdir(parents=True, exist_ok=True)
  out.write_text(json.dumps(dict(summary=summary, episodes=results)))
  print(f'Saved {out}')


if __name__ == '__main__':
  main()
