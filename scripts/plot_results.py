"""Make every chart in docs/figures from data and result files.

  python scripts/plot_results.py            (skips charts whose inputs are missing)
"""

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

import numpy as np  # noqa: E402

import plot_style as S  # noqa: E402
from go2vla import constants as C  # noqa: E402
from go2vla import episodes as E  # noqa: E402

S.setup()
plt = S.plt
FIG = ROOT / 'docs' / 'figures'
RES = ROOT / 'docs' / 'results'
FIG.mkdir(parents=True, exist_ok=True)
MODELS = [('vla_main', 'VLA (full)'),
          ('ablation_cls_only', 'No patch tokens'),
          ('ablation_no_text', 'No language')]


def save(fig, name):
  fig.savefig(FIG / name)
  plt.close(fig)
  print('wrote', name)


def load(name):
  p = RES / name
  return json.loads(p.read_text()) if p.exists() else None


# ----------------------------------------------------------------- data
def plot_data():
  summ = json.loads((ROOT / 'data' / 'sim' / 'summary.json').read_text())
  fig, ax = plt.subplots(1, 3, figsize=(11, 3.2))
  steps = [r['steps'] for r in summ]
  ax[0].hist(np.array(steps) * C.CONTROL_DT, bins=20, color=S.BLUE)
  ax[0].set(title='Episode length', xlabel='seconds', ylabel='episodes')
  targets = [r['target'] for r in summ]
  names = ['_'.join(o) for o in C.OBJECTS]
  counts = [targets.count(n) for n in names]
  colors = [S.ORANGE if tuple(n.split('_')) in C.HELDOUT_TARGETS else S.BLUE
            for n in names]
  ax[1].barh([n.replace('_', ' ') for n in names], counts, color=colors)
  ax[1].set(title='Target object (orange = held out)', xlabel='episodes')
  acts = []
  for f in E.list_episodes(ROOT / 'data' / 'sim')[:120]:
    acts.append(E.Episode(f).action)
  cmd = C.action_to_command(np.concatenate(acts))
  ax[2].hist(cmd[:, 0], bins=30, alpha=0.7, label='vx (m/s)', color=S.BLUE)
  ax[2].hist(cmd[:, 2], bins=30, alpha=0.7, label='wz (rad/s)',
             color=S.ORANGE)
  ax[2].set(title='Expert commands', ylabel='steps')
  ax[2].legend()
  fig.tight_layout()
  save(fig, 'data_overview.png')

  # Example frames with their instructions.
  files = E.list_episodes(ROOT / 'data' / 'sim')
  fig, axes = plt.subplots(2, 4, figsize=(11, 3.9))
  for ax_, f in zip(axes.flat, files[:8]):
    ep = E.Episode(f)
    t = len(ep) // 2
    ax_.imshow(ep.frame(t))
    ax_.set_title(f'"{ep.instruction}"', fontsize=8)
    ax_.axis('off')
  fig.suptitle('Simulated front-camera frames and instructions',
               fontweight='bold')
  fig.tight_layout()
  save(fig, 'data_samples.png')


def plot_real_data():
  files = E.list_episodes(ROOT / 'data' / 'real' / 'episodes')
  files = [f for f in files if E.Episode(f).d['frame_offsets'].size > 1]
  if not files:
    return
  fig, axes = plt.subplots(2, 4, figsize=(11, 3.9))
  pick = np.linspace(0, len(files) - 1, min(8, len(files))).astype(int)
  for ax_, i in zip(axes.flat, pick):
    ep = E.Episode(files[i])
    ax_.imshow(ep.frame(len(ep) // 3))
    ax_.set_title(f'"{ep.instruction}"', fontsize=8)
  for ax_ in axes.flat:
    ax_.axis('off')
  fig.suptitle('Real Go2 front-camera frames and instructions',
               fontweight='bold')
  fig.tight_layout()
  save(fig, 'real_samples.png')


# -------------------------------------------------------------- training
def plot_training():
  fig, ax = plt.subplots(1, 2, figsize=(11, 3.4))
  for (name, label), c in zip(MODELS, S.SERIES):
    p = ROOT / 'runs' / name / 'metrics.json'
    if not p.exists():
      continue
    m = json.loads(p.read_text())
    steps_per_epoch = m['step'][-1] / len(m['epoch']) if m['step'] else 1
    ax[0].plot(m['step'], S.smooth(m['train_loss'], 0.8), color=c,
               label=label)
    ax[1].plot(np.array(m['epoch']) * steps_per_epoch,
               m['val_loss']['sim'], color=c, label=label, marker='o',
               markersize=3)
  ax[0].set(title='Training loss (L1, smoothed)', xlabel='gradient step')
  ax[1].set(title='Validation loss (held-out episodes)',
            xlabel='gradient step')
  ax[0].legend()
  fig.tight_layout()
  save(fig, 'training_curves.png')


# ------------------------------------------------------------ evaluation
def plot_eval():
  rows = []
  for name, label in MODELS:
    for split in ('seen', 'heldout', 'template'):
      r = load(f'eval_{name}_{split}.json')
      if r:
        rows.append((label, split, r['summary']))
  if not rows:
    return
  splits = ['seen', 'heldout', 'template']
  split_label = {'seen': 'New rooms', 'heldout': 'Held-out object',
                 'template': 'Unseen phrasing'}
  fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
  labels = [l for _, l in MODELS]
  for k, metric in enumerate(('success', 'spl')):
    width = 0.8 / len(splits)
    for j, sp in enumerate(splits):
      vals, errs, xs = [], [], []
      for i, lab in enumerate(labels):
        r = [s for l, s2, s in rows if l == lab and s2 == sp]
        if r:
          xs.append(i + (j - 1) * width)
          vals.append(r[0][metric] * 100)
          errs.append(r[0]['success_ci95'] * 100 if metric == 'success'
                      else 0)
      if xs:
        bars = ax[k].bar(xs, vals, width, yerr=errs if metric == 'success'
                         else None, label=split_label[sp],
                         color=S.SERIES[j], capsize=3)
        ax[k].bar_label(bars, fmt='%.0f', fontsize=8, padding=2)
    ax[k].set_xticks(range(len(labels)), labels)
    ax[k].set_ylim(0, 110)
    ax[k].set_ylabel('%')
  ax[0].set_title('Closed-loop success rate (95% CI)')
  ax[1].set_title('SPL (success weighted by path length)')
  ax[0].legend(loc='upper right', fontsize=8)
  fig.tight_layout()
  save(fig, 'eval_success.png')

  r = load('eval_vla_main_seen.json')
  if r:
    by = {}
    for e in r['episodes']:
      by.setdefault(e['target'], []).append(e['success'])
    for sp in ('heldout',):
      rr = load(f'eval_vla_main_{sp}.json')
      if rr:
        for e in rr['episodes']:
          by.setdefault(e['target'], []).append(e['success'])
    names = ['_'.join(o) for o in C.OBJECTS if '_'.join(o) in by]
    fig, ax = plt.subplots(figsize=(8, 3.2))
    vals = [100 * np.mean(by[n]) for n in names]
    colors = [S.ORANGE if tuple(n.split('_')) in C.HELDOUT_TARGETS
              else S.BLUE for n in names]
    bars = ax.bar([n.replace('_', '\n') for n in names], vals, color=colors)
    ax.bar_label(bars, fmt='%.0f', fontsize=8)
    ax.set(title='VLA success by target object (orange = never a training '
           'target)', ylabel='success %', ylim=(0, 110))
    fig.tight_layout()
    save(fig, 'eval_per_object.png')

    trajs = [e for e in r['episodes'] if 'traj' in e][:6]
    fig, axes = plt.subplots(1, len(trajs), figsize=(2.2 * len(trajs), 2.6))
    for ax_, e in zip(np.atleast_1d(axes), trajs):
      tr = np.array(e['traj'])
      for name, pos in e['objects'].items():
        col, shape = name.split('_')
        marker = {'ball': 'o', 'box': 's', 'cylinder': '^'}[shape]
        ax_.scatter(*pos, s=120 if name == e['target'] else 60,
                    c=[C.COLORS[col]], marker=marker,
                    edgecolors='k' if name == e['target'] else 'none',
                    linewidths=2, zorder=3)
      ax_.plot(tr[:, 0], tr[:, 1], color=S.TEXT, lw=1.3)
      ax_.scatter(*tr[0], c='k', s=15, marker='x')
      ax_.set_xlim(-C.ARENA_HALF, C.ARENA_HALF)
      ax_.set_ylim(-C.ARENA_HALF, C.ARENA_HALF)
      ax_.set_aspect('equal')
      ax_.set_xticks([])
      ax_.set_yticks([])
      ok = 'OK' if e['success'] else 'fail'
      ax_.set_title(f'{e["instruction"]} ({ok})', fontsize=7)
    fig.suptitle('Top-down paths driven by the VLA (x = start, outlined = '
                 'instructed object)', fontsize=10, fontweight='bold')
    fig.tight_layout()
    save(fig, 'trajectories.png')


def plot_grounding():
  """Same image, different instructions -> different heat maps."""
  p = ROOT / 'docs' / 'results' / 'grounding_examples.npz'
  if not p.exists():
    return
  z = np.load(p, allow_pickle=False)
  imgs, sims, texts = z['images'], z['sims'], z['texts']
  n = len(imgs)
  fig, axes = plt.subplots(n, 3, figsize=(9, 2.2 * n))
  axes = np.atleast_2d(axes)
  for i in range(n):
    axes[i, 0].imshow(imgs[i])
    axes[i, 0].set_title('front camera', fontsize=8)
    for j in range(2):
      s = sims[i, j].reshape(7, 7)
      axes[i, j + 1].imshow(imgs[i])
      axes[i, j + 1].imshow(s, cmap='inferno', alpha=0.55,
                            extent=(0, imgs[i].shape[1], imgs[i].shape[0], 0))
      axes[i, j + 1].set_title(f'"{texts[i, j]}"', fontsize=8)
    for ax_ in axes[i]:
      ax_.axis('off')
  fig.suptitle('Language grounding: patch-instruction similarity inside the '
               'VLA', fontweight='bold')
  fig.tight_layout()
  save(fig, 'grounding.png')


# ------------------------------------------------------------- real dog
def plot_real():
  r = load('eval_real.json')
  if not r:
    return
  fig, ax = plt.subplots(1, 2, figsize=(11, 3.4))
  models = list(r['models'].keys())
  dims = ['vx', 'vy', 'wz']
  width = 0.8 / len(models)
  for i, mname in enumerate(models):
    vals = r['models'][mname]['mae_per_dim']
    bars = ax[0].bar(np.arange(3) + (i - (len(models) - 1) / 2) * width, vals,
                     width, label=mname, color=S.SERIES[i])
    ax[0].bar_label(bars, fmt='%.2f', fontsize=8)
  ax[0].set_xticks(range(3), dims)
  ax[0].set(title='Real-dog action error (held-out episodes)',
            ylabel='mean |error| (normalized)')
  ax[0].legend(fontsize=8)
  tr = r.get('trace')
  if tr:
    t = np.arange(len(tr['human'])) * C.CONTROL_DT
    hum = C.action_to_command(np.array(tr['human']))
    ax[1].plot(t, hum[:, 2], color=S.TEXT, label='human wz')
    for i, mname in enumerate(models):
      pr = C.action_to_command(np.array(tr['pred'][mname]))
      ax[1].plot(t, pr[:, 2], color=S.SERIES[i], label=f'{mname} wz',
                 alpha=0.85)
    ax[1].set(title=f'"{tr["instruction"]}": turn rate', xlabel='s',
              ylabel='rad/s')
    ax[1].legend(fontsize=8)
  fig.tight_layout()
  save(fig, 'real_eval.png')


def plot_architecture():
  fig, ax = plt.subplots(figsize=(10, 3.3))
  ax.axis('off')
  ax.set_xlim(0, 10)
  ax.set_ylim(0, 3.3)

  def box(x, y, w, h, text, color):
    ax.add_patch(plt.Rectangle((x, y), w, h, facecolor=color, alpha=0.18,
                               edgecolor=color, lw=1.5))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=8.5)

  def arrow(x0, y0, x1, y1):
    ax.annotate('', (x1, y1), (x0, y0),
                arrowprops=dict(arrowstyle='->', color=S.TEXT2, lw=1.2))
  box(0.1, 2.0, 1.6, 0.9, 'Front camera\n(Go2 head, 5 Hz)', S.BLUE)
  box(0.1, 0.4, 1.6, 0.9, 'Instruction\n"go to the red ball"', S.ORANGE)
  box(2.2, 2.0, 1.9, 0.9, 'CLIP ViT-B/32\n(frozen, 88 M)\nCLS + 7x7 patches',
      S.BLUE)
  box(2.2, 0.4, 1.9, 0.9, 'CLIP text encoder\n(frozen, 63 M)', S.ORANGE)
  box(4.6, 1.2, 1.7, 0.9, 'Grounding map\npatch . text sim\n+ FiLM(text)',
      S.AQUA)
  box(6.7, 1.0, 1.5, 1.3, 'Transformer\n2 layers, d=128\n[ACT] CLS TXT\n'
      '+ 49 patches', S.VIOLET)
  box(8.6, 1.0, 1.3, 1.3, 'Mode: search /\napproach / stop\n+ 4-step chunk\n(vx, vy, wz)\n-> Move()',
      S.GREEN)
  arrow(1.7, 2.45, 2.2, 2.45)
  arrow(1.7, 0.85, 2.2, 0.85)
  arrow(4.1, 2.45, 4.6, 1.8)
  arrow(4.1, 0.85, 4.6, 1.5)
  arrow(6.3, 1.65, 6.7, 1.65)
  arrow(8.2, 1.65, 8.6, 1.65)
  ax.text(7.45, 0.55, 'trainable, 0.77 M params', ha='center', fontsize=8,
          color=S.TEXT2)
  save(fig, 'architecture.png')


def main():
  for fn in (plot_architecture, plot_data, plot_real_data, plot_training,
             plot_eval, plot_grounding, plot_real):
    try:
      fn()
    except FileNotFoundError as e:
      print(f'skip {fn.__name__}: {e}')


if __name__ == '__main__':
  main()
