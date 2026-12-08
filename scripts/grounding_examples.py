"""Save examples of the VLA's language grounding map for the report.

For a few random rooms we point the dog's camera between two objects and ask
the model about each of them in turn. If the grounding works, the 7x7
patch-instruction similarity map lights up on a different object for each
instruction even though the image is identical.
Output: docs/results/grounding_examples.npz (plotted by plot_results.py).
"""

import os
import pathlib
import sys

os.environ.setdefault('MUJOCO_GL', 'osmesa' if sys.platform.startswith(
    'linux') else 'glfw')
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

from go2vla.clip_backbone import ClipBackbone  # noqa: E402,I100
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from evaluate_sim import VLAPolicy  # noqa: E402
from go2vla.env import Go2LangNavEnv  # noqa: E402


def main(ckpt=str(ROOT / 'runs' / 'vla_main' / 'model.pt'), n=3, seed=31):
  policy = VLAPolicy(ckpt, ClipBackbone(os.environ.get('GO2VLA_CLIP_WEIGHTS')))
  env = Go2LangNavEnv(seed=seed)
  images, sims, texts = [], [], []
  while len(images) < n:
    env.reset()
    a, b = env.objects[0], env.objects[1]
    pa, pb = env.obj_pos[a], env.obj_pos[b]
    mid = (pa + pb) / 2
    if np.linalg.norm(pa - pb) > 2.2:
      continue
    away = mid - (pb - pa)[::-1] * np.array([1, -1]) / np.linalg.norm(
        pb - pa) * 2.3
    if np.abs(away).max() > 3.2:
      continue
    d = env.data
    d.qpos[env.base_qpos] = (*away, np.arctan2(*(mid - away)[::-1]))
    mujoco.mj_forward(env.model, d)
    img = env.render_camera()
    pair = [f'go to the {o[0]} {o[1]}' for o in (a, b)]
    _, sim = policy([img, img], pair, [np.array([-1, 0, 0], np.float32)] * 2)
    images.append(img)
    sims.append(sim)
    texts.append(pair)
  out = ROOT / 'docs' / 'results' / 'grounding_examples.npz'
  np.savez(out, images=np.stack(images), sims=np.stack(sims),
           texts=np.array(texts))
  print('Saved', out)


if __name__ == '__main__':
  main()
