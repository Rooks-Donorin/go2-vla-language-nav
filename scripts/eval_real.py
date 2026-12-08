"""Evaluate models offline on held-out REAL-dog episodes.

We cannot reset the real world like a simulator, so on real data we measure
how close the VLA's commands are to what the human driver did, frame by
frame, on episodes not used for fine-tuning (every 5th episode).

  python scripts/eval_real.py --models "Sim only (zero-shot)=runs/vla_main/model.pt" \
      "Sim + real fine-tune=runs/vla_real_ft/model.pt"
Output: docs/results/eval_real.json (plotted by plot_results.py).
"""

import argparse
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from go2vla import model as M  # noqa: E402
from train import Data  # noqa: E402


def main():
  p = argparse.ArgumentParser()
  p.add_argument('--cache', default=str(ROOT / 'cache' / 'real.npz'))
  p.add_argument('--models', nargs='+', required=True)
  p.add_argument('--all', action='store_true',
                 help='use every real episode (when no model saw real data)')
  a = p.parse_args()
  data = Data(a.cache, 'real')
  _, vidx = data.split(5)
  if a.all or len(vidx) == 0:
    vidx = np.arange(len(data.ep))
  out = dict(models={}, n_frames=int(len(vidx)),
             n_episodes=int(len(np.unique(data.ep[vidx]))))
  # Trace: the longest held-out episode.
  eps = np.unique(data.ep[vidx])
  trace_ep = max(eps, key=lambda e: (data.ep == e).sum())
  tidx = np.where(data.ep == trace_ep)[0]
  out['trace'] = dict(instruction=str(data.instruction[trace_ep]),
                      human=data.chunk[tidx, 0].numpy().tolist(), pred={})
  for spec in a.models:
    name, path = spec.split('=', 1)
    model, _ = M.load(path)
    with torch.no_grad():
      cls, patches, text, prev, chunk, _ = data.batch(vidx)
      pred, _ = model(cls, patches, text, prev)
      act, _ = M.decide(pred, model.mode_logits)
      err = (torch.from_numpy(act) - chunk[:, 0]).abs()
      cls, patches, text, prev, _, _ = data.batch(tidx)
      tp, _ = model(cls, patches, text, prev)
      tp, _ = M.decide(tp, model.mode_logits)
    out['models'][name] = dict(mae=float(err.mean()),
                               mae_per_dim=err.mean(0).tolist())
    out['trace']['pred'][name] = tp.tolist()
    print(f'{name}: MAE {err.mean():.3f} per dim {err.mean(0).numpy().round(3)}')
  res = ROOT / 'docs' / 'results' / 'eval_real.json'
  res.write_text(json.dumps(out))
  print('Saved', res)


if __name__ == '__main__':
  main()
