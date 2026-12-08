"""Train the VLA action head on cached CLIP features (behavior cloning).

  python scripts/train.py --name vla_main                    # full model
  python scripts/train.py --name ablation_no_text --no-text  # vision only
  python scripts/train.py --name ablation_cls_only --no-patches
  # fine-tune on real-dog data (sim + real mix, real oversampled):
  python scripts/train.py --name vla_real_ft --init runs/vla_main/model.pt \
      --real cache/real.npz --epochs 15 --lr 1e-4

Loss: L1 between the predicted 4-step action chunk and the demonstrated
actions (first step weighted x2). Augmentation in feature space: horizontal
mirroring (flip the 7x7 patch grid left-right and negate vy and wz), feature
noise, and patch dropout. 10% of episodes are held out for validation.
Outputs runs/<name>/model.pt and runs/<name>/metrics.json.
"""

import argparse
import json
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from go2vla import constants as C  # noqa: E402
from go2vla import model as M  # noqa: E402

MIRROR_IDX = np.arange(49).reshape(7, 7)[:, ::-1].reshape(-1)


class Data:
  """All frames of one cache, with 4-step action-chunk labels."""

  def __init__(self, path, source):
    z = np.load(path)
    self.cls = torch.from_numpy(z['cls'])
    self.patches = torch.from_numpy(z['patches'])
    self.text = torch.from_numpy(z['text'])
    self.ep = z['ep']
    self.prev = torch.from_numpy(z['prev_action'].astype(np.float32))
    act = z['action'].astype(np.float32)
    n = len(act)
    idx = np.arange(n)[:, None] + np.arange(C.CHUNK)[None]
    idx = np.minimum(idx, n - 1)
    # Do not run past the end of the episode: repeat its last action.
    last = np.zeros(n, int)
    for e in np.unique(self.ep):
      w = np.where(self.ep == e)[0]
      last[w] = w[-1]
    idx = np.minimum(idx, last[:, None])
    self.chunk = torch.from_numpy(act[idx])
    self.source = source
    self.instruction = z['instruction']
    self.n_eps = len(self.text)

  def split(self, val_every=10):
    val = (self.ep % val_every) == 0
    return np.where(~val)[0], np.where(val)[0]

  def batch(self, idx, augment=False, rng=None):
    idx = torch.as_tensor(idx)
    cls, patches = self.cls[idx].float(), self.patches[idx].float()
    text = self.text[torch.as_tensor(self.ep[idx.numpy()])]
    prev, chunk = self.prev[idx].clone(), self.chunk[idx].clone()
    if augment:
      flip = torch.from_numpy(rng.random(len(idx)) < 0.5)
      if flip.any():
        patches[flip] = patches[flip][:, MIRROR_IDX]
        chunk[flip, :, 1:] *= -1
        prev[flip, 1:] *= -1
      patches = patches + 0.01 * torch.randn_like(patches)
      cls = cls + 0.01 * torch.randn_like(cls)
      keep = (torch.rand(patches.shape[:2]) > 0.1).float()[..., None]
      patches = patches * keep
      prev = prev + 0.05 * torch.randn_like(prev)
    return cls, patches, text, prev, chunk


def l1_loss(pred, target):
  w = torch.ones(C.CHUNK)
  w[0] = 2.0
  return ((pred - target).abs().mean(-1) * w).sum(-1).mean() / w.sum()


def evaluate(model, data, idx, bs=1024):
  model.eval()
  losses, first = [], []
  with torch.no_grad():
    for i in range(0, len(idx), bs):
      cls, patches, text, prev, chunk = data.batch(idx[i:i + bs])
      pred, _ = model(cls, patches, text, prev)
      losses.append(float(l1_loss(pred, chunk)) * len(chunk))
      first.append((pred[:, 0] - chunk[:, 0]).abs().sum(0).numpy())
  n = len(idx)
  return sum(losses) / n, (np.sum(first, 0) / n).tolist()


def main():
  p = argparse.ArgumentParser()
  p.add_argument('--name', default='vla_main')
  p.add_argument('--sim', default=str(ROOT / 'cache' / 'sim.npz'))
  p.add_argument('--real', default=None)
  p.add_argument('--real-weight', type=float, default=0.5,
                 help='fraction of each batch drawn from real data')
  p.add_argument('--init', default=None)
  p.add_argument('--no-text', action='store_true')
  p.add_argument('--no-patches', action='store_true')
  p.add_argument('--epochs', type=int, default=30)
  p.add_argument('--batch', type=int, default=256)
  p.add_argument('--lr', type=float, default=3e-4)
  p.add_argument('--seed', type=int, default=0)
  p.add_argument('--threads', type=int, default=0)
  a = p.parse_args()
  if a.threads:
    torch.set_num_threads(a.threads)
  torch.manual_seed(a.seed)
  rng = np.random.default_rng(a.seed)
  out = ROOT / 'runs' / a.name
  out.mkdir(parents=True, exist_ok=True)

  sets = [Data(a.sim, 'sim')]
  if a.real:
    sets.append(Data(a.real, 'real'))
  splits = [d.split(10 if d.source == 'sim' else 5) for d in sets]
  if a.init:
    model, _ = M.load(a.init)
    model.train()
  else:
    model = M.VLAHead(use_text=not a.no_text, use_patches=not a.no_patches)
  n_params = sum(p.numel() for p in model.parameters())
  print(f'{a.name}: {n_params / 1e6:.2f} M trainable parameters; '
        + ', '.join(f'{d.source}: {len(s[0])} train / {len(s[1])} val frames'
                    for d, s in zip(sets, splits)))
  opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
  steps_per_epoch = max(1, len(splits[0][0]) // a.batch)
  total = steps_per_epoch * a.epochs
  sched = torch.optim.lr_scheduler.OneCycleLR(
      opt, a.lr, total_steps=total, pct_start=0.1)
  hist = dict(step=[], train_loss=[], epoch=[], val_loss={}, val_first={})
  for d in sets:
    hist['val_loss'][d.source] = []
    hist['val_first'][d.source] = []
  t0, step = time.time(), 0
  for epoch in range(a.epochs):
    model.train()
    perm = rng.permutation(splits[0][0])
    for b in range(steps_per_epoch):
      idx = perm[b * a.batch:(b + 1) * a.batch]
      batches = [sets[0].batch(idx, True, rng)]
      if len(sets) > 1:
        n_real = int(a.batch * a.real_weight)
        ridx = rng.choice(splits[1][0], n_real)
        batches = [sets[0].batch(idx[:a.batch - n_real], True, rng),
                   sets[1].batch(ridx, True, rng)]
      parts = list(zip(*batches))
      cls, patches, text, prev, chunk = [torch.cat(x) for x in parts]
      pred, _ = model(cls, patches, text, prev)
      loss = l1_loss(pred, chunk)
      opt.zero_grad()
      loss.backward()
      torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
      opt.step()
      sched.step()
      step += 1
      if step % 10 == 0:
        hist['step'].append(step)
        hist['train_loss'].append(float(loss))
    hist['epoch'].append(epoch + 1)
    msg = []
    for d, (_, vidx) in zip(sets, splits):
      vl, vf = evaluate(model, d, vidx)
      hist['val_loss'][d.source].append(vl)
      hist['val_first'][d.source].append(vf)
      msg.append(f'val[{d.source}] {vl:.4f}')
    print(f'epoch {epoch + 1:3d}  train {float(loss):.4f}  '
          + '  '.join(msg) + f'  ({time.time() - t0:.0f}s)', flush=True)
  M.save(model, out / 'model.pt', extra=dict(name=a.name))
  hist.update(name=a.name, params=n_params, minutes=(time.time() - t0) / 60,
              args=vars(a))
  (out / 'metrics.json').write_text(json.dumps(hist))
  print(f'Saved {out / "model.pt"}')


if __name__ == '__main__':
  main()
