"""Run frozen CLIP once over a data folder and cache the features.

  python scripts/embed.py --data data/sim            -> cache/sim.npz
  python scripts/embed.py --data data/real/episodes  -> cache/real.npz

The cache holds, for every frame: CLS (512), 49 patch tokens (49x512, fp16),
its episode index and time step; plus each episode's instruction embedding,
action labels and previous actions. Re-running skips if the cache is newer
than every episode file.
"""

import argparse
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from go2vla import episodes as E  # noqa: E402
from go2vla.clip_backbone import ClipBackbone  # noqa: E402


def main():
  p = argparse.ArgumentParser()
  p.add_argument('--data', default=str(ROOT / 'data' / 'sim'))
  p.add_argument('--out', default=None)
  p.add_argument('--clip-weights', default=None)
  p.add_argument('--force', action='store_true')
  a = p.parse_args()
  files = E.list_episodes(a.data)
  if not files:
    sys.exit(f'No episodes in {a.data}')
  name = pathlib.Path(a.data).name
  name = 'real' if name == 'episodes' else name
  out = pathlib.Path(a.out or ROOT / 'cache' / f'{name}.npz')
  if (out.exists() and not a.force and out.stat().st_mtime >
      max(f.stat().st_mtime for f in files)):
    print(f'{out} is up to date')
    return
  clip = ClipBackbone(a.clip_weights)
  cls, patches, ep_idx, t_idx, act, prev = [], [], [], [], [], []
  instr, names = [], []
  t0 = time.time()
  for i, f in enumerate(files):
    ep = E.Episode(f)
    c, pt = clip.encode_images(ep.frames())
    cls.append(c)
    patches.append(pt)
    ep_idx.append(np.full(len(ep), i))
    t_idx.append(np.arange(len(ep)))
    act.append(ep.action)
    prev.append(ep.prev_action)
    instr.append(ep.instruction)
    names.append(f.stem)
    if i % 20 == 0:
      n = sum(len(x) for x in cls)
      print(f'{i + 1}/{len(files)} episodes, {n} frames, '
            f'{n / (time.time() - t0):.1f} frames/s')
  text = clip.encode_texts(instr)
  out.parent.mkdir(parents=True, exist_ok=True)
  np.savez(out, cls=np.concatenate(cls), patches=np.concatenate(patches),
           ep=np.concatenate(ep_idx), t=np.concatenate(t_idx),
           action=np.concatenate(act), prev_action=np.concatenate(prev),
           text=text, instruction=np.array(instr), names=np.array(names))
  print(f'Saved {out}')


if __name__ == '__main__':
  main()
