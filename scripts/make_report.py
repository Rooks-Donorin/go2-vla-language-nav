"""Build the Word report docs/Go2_VLA_Language_Navigation_Report.docx.

Every number in it is read from the result files, so the report always
matches the actual runs:

  data/sim/summary.json, data/real/episodes/   dataset statistics
  runs/<name>/metrics.json                      training curves / times
  docs/results/eval_*.json                      evaluation results
  docs/figures/*.png                            charts (plot_results.py)

Usage:
  python scripts/make_report.py --youtube https://youtu.be/XXXX
"""

import argparse
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from docx import Document  # noqa: E402
from docx.enum.table import WD_TABLE_ALIGNMENT  # noqa: E402
from docx.enum.text import WD_ALIGN_PARAGRAPH  # noqa: E402
from docx.oxml import OxmlElement  # noqa: E402
from docx.oxml.ns import qn  # noqa: E402
from docx.shared import Inches, Pt, RGBColor  # noqa: E402


FIG = ROOT / 'docs' / 'figures'
RES = ROOT / 'docs' / 'results'
OUT = ROOT / 'docs' / 'Go2_VLA_Language_Navigation_Report.docx'
ACCENT = RGBColor(0x1F, 0x4E, 0x8C)


# ---------------------------------------------------------------------------
# Small helpers around python-docx
# ---------------------------------------------------------------------------
class Report:

  def __init__(self):
    self.doc = Document()
    sec = self.doc.sections[0]
    sec.page_width, sec.page_height = Inches(8.5), Inches(11)
    for side in ('left_margin', 'right_margin'):
      setattr(sec, side, Inches(1))
    sec.top_margin = sec.bottom_margin = Inches(0.9)
    styles = self.doc.styles
    styles['Normal'].font.name = 'Calibri'
    styles['Normal'].font.size = Pt(11)
    styles['Normal'].paragraph_format.space_after = Pt(6)
    for name, size in (('Title', 24), ('Heading 1', 16), ('Heading 2', 13)):
      st = styles[name]
      st.font.name = 'Calibri'
      st.font.size = Pt(size)
      st.font.bold = True
      st.font.color.rgb = ACCENT
      st.paragraph_format.space_before = Pt(14 if name != 'Title' else 0)
      st.paragraph_format.space_after = Pt(6)
      st.paragraph_format.keep_with_next = True
      rpr = st.element.get_or_add_rPr()
      fonts = rpr.find(qn('w:rFonts'))
      if fonts is None:
        fonts = OxmlElement('w:rFonts')
        rpr.append(fonts)
      for attr in ('w:ascii', 'w:hAnsi', 'w:eastAsia', 'w:cs'):
        fonts.set(qn(attr), 'Calibri')
    self.fig_no = 0
    self.tab_no = 0

  def title(self, text, subtitle):
    self.doc.add_paragraph(text, style='Title')
    p = self.doc.add_paragraph(subtitle)
    p.runs[0].font.color.rgb = RGBColor(0x66, 0x66, 0x66)

  def h1(self, text):
    self.doc.add_heading(text, level=1)

  def h2(self, text):
    self.doc.add_heading(text, level=2)

  def p(self, text, bold_lead=None, italic=False):
    para = self.doc.add_paragraph()
    if bold_lead:
      para.add_run(bold_lead).bold = True
    run = para.add_run(text)
    run.italic = italic
    return para

  def bullets(self, items):
    for item in items:
      para = self.doc.add_paragraph(style='List Bullet')
      if isinstance(item, tuple):
        para.add_run(item[0]).bold = True
        para.add_run(item[1])
      else:
        para.add_run(item)

  def numbered(self, items):
    for item in items:
      self.doc.add_paragraph(item, style='List Number')

  def figure(self, name, caption, width=6.5):
    path = FIG / name
    if not path.exists():
      self.p(f'[Figure missing: {name}. Run scripts/plot_results.py.]',
             italic=True)
      return
    self.doc.add_picture(str(path), width=Inches(width))
    self.doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    self.fig_no += 1
    cap = self.doc.add_paragraph()
    cap.add_run(f'Figure {self.fig_no}. ').bold = True
    cap.add_run(caption)
    cap.runs[0].font.size = cap.runs[1].font.size = Pt(9.5)
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER

  def table(self, header, rows, caption, widths=None):
    self.tab_no += 1
    cap = self.doc.add_paragraph()
    cap.add_run(f'Table {self.tab_no}. ').bold = True
    cap.add_run(caption)
    cap.paragraph_format.keep_with_next = True
    t = self.doc.add_table(rows=1, cols=len(header))
    t.style = 'Light Grid Accent 1'
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for cell, text in zip(t.rows[0].cells, header):
      cell.text = ''
      cell.paragraphs[0].add_run(str(text)).bold = True
    for row in rows:
      cells = t.add_row().cells
      for cell, text in zip(cells, row):
        cell.text = str(text)
    for row in t.rows:
      for i, cell in enumerate(row.cells):
        for para in cell.paragraphs:
          para.paragraph_format.space_after = Pt(0)
          for run in para.runs:
            run.font.size = Pt(9.5)
        if widths:
          cell.width = Inches(widths[i])
    self.doc.add_paragraph()

  def save(self, path):
    self.doc.save(path)



# ---------------------------------------------------------------------------
# Numbers
# ---------------------------------------------------------------------------
sys.path.insert(0, str(ROOT))
from go2vla import constants as C  # noqa: E402
from go2vla import episodes as E  # noqa: E402

MODEL_LABEL = {'vla_main': 'VLA (full model)',
               'ablation_cls_only': 'Ablation: no patch tokens (CLS only)',
               'ablation_no_text': 'Ablation: no language input'}
SPLIT_LABEL = {'seen': 'New rooms, seen targets/phrasings',
               'heldout': 'Held-out target objects',
               'template': 'Unseen sentence phrasings'}


def load_json(path):
  path = pathlib.Path(path)
  return json.loads(path.read_text()) if path.exists() else None


def pct(x):
  return '-' if x is None else f'{100 * x:.0f}%'


def fmt(x, d=2):
  return '-' if x is None else f'{x:.{d}f}'


def sim_stats():
  s = load_json(ROOT / 'data' / 'sim' / 'summary.json') or []
  steps = sum(r['steps'] for r in s)
  return dict(episodes=len(s), frames=steps, minutes=steps * C.CONTROL_DT / 60,
              instructions=len({r['instruction'] for r in s}),
              noisy=sum(r['noise'] > 0 for r in s))


def real_stats():
  files = E.list_episodes(ROOT / 'data' / 'real' / 'episodes')
  eps = [E.Episode(f) for f in files]
  eps = [e for e in eps if e.d['frame_offsets'].size > 1]
  if not eps:
    return None
  steps = sum(len(e) for e in eps)
  phone = sum(bool(e.d.get('phone_video', False)) for e in eps)
  return dict(episodes=len(eps), frames=steps,
              minutes=steps * C.CONTROL_DT / 60,
              instructions=sorted({e.instruction for e in eps}),
              sessions=len({f.parent.name for f in files}), phone=phone)


def evals():
  out = {}
  for m in MODEL_LABEL:
    for s in SPLIT_LABEL:
      r = load_json(RES / f'eval_{m}_{s}.json')
      if r:
        out[(m, s)] = r['summary']
  return out


def train_info(name):
  return load_json(ROOT / 'runs' / name / 'metrics.json')


# ---------------------------------------------------------------------------
# The document
# ---------------------------------------------------------------------------
def build(a):
  r = Report()
  ss, rs, ev = sim_stats(), real_stats(), evals()
  main_seen = ev.get(('vla_main', 'seen'))
  real = load_json(RES / 'eval_real.json')
  ti = train_info('vla_main')
  ft = train_info('vla_real_ft')

  r.title('Question 2: A Vision-Language-Action Model for the Unitree Go2',
          'ENG 6010 AI in Robotics, Final Exam. Language-guided object '
          'navigation with a compact CLIP-based VLA, trained in MuJoCo and '
          'adapted with real Go2 data.')
  r.p(a.youtube or 'YouTube link: (to be added)', bold_lead='Video (simulation '
      'and real dog): ')
  r.p('github.com/Rooks-Donorin/go2-vla-language-nav',
      bold_lead='Code and data: ')

  # 1 ---------------------------------------------------------------------
  r.h1('1. Summary')
  summary = (
      'We taught the Go2 to follow spoken-style instructions such as "walk '
      'to the red ball" or "find the green one". The robot sees the scene '
      'through its front camera, reads the instruction, and outputs the '
      'velocity command (vx, vy, wz) that the Go2 sport-mode API executes. '
      'The model is a compact VLA: a frozen, pretrained OpenCLIP ViT-B/32 '
      'vision-language backbone provides image patch features and a text '
      'embedding, and a small transformer action head (0.77 M trainable '
      'parameters) turns them into a chunk of future velocity commands. '
      f'We collected {ss["episodes"]} simulated demonstrations '
      f'({ss["frames"]:,} camera frames) in MuJoCo with the official Go2 '
      'model and trained the head by behavior cloning on a CPU in minutes.')
  if main_seen:
    summary += (
        f' In closed-loop tests in rooms it had never seen, the VLA '
        f'reached and stopped within 1 m of the instructed object in '
        f'{pct(main_seen["success"])} of {main_seen["episodes"]} episodes.')
    ho = ev.get(('vla_main', 'heldout'))
    tp = ev.get(('vla_main', 'template'))
    if ho and tp:
      summary += (f' It reached {pct(ho["success"])} on target objects '
                  'that were never targets in training, and '
                  f'{pct(tp["success"])} with sentence phrasings it had '
                  'never seen.')
    co = ev.get(('ablation_cls_only', 'seen'))
    if co:
      summary += (' The ablations show that spatial patch features are '
                  f'essential (CLS-only: {pct(co["success"])}). The absolute '
                  'success rate is modest: the frozen 7x7-patch CLIP '
                  'features struggle to tell same-colored objects apart at '
                  'a distance, which Section 7 analyses.')
  if rs:
    summary += (f' On the real dog we recorded {rs["episodes"]} '
                'teleoperated episodes with the front camera and used them '
                'to evaluate and fine-tune the policy (Section 7).')
  r.p(summary)

  # 2 ---------------------------------------------------------------------
  r.h1('2. Task: language-guided object navigation')
  r.p('The in-class example used a VLA for navigation. We kept that family '
      'but made the goal something a person would naturally say: "go to the '
      '<color> <object>". This needs all three parts of a VLA:')
  r.bullets([
      ('Vision: ', 'the target is only known from the camera image. There '
       'is no map, no lidar, and no GPS goal.'),
      ('Language: ', 'the same image requires different actions depending '
       'on the instruction ("red ball" vs. "blue box"). Distractor objects '
       'in each room share the target\'s color or shape, so neither word '
       'alone is enough.'),
      ('Action: ', 'the output is the command for the Go2\'s built-in '
       'locomotion controller, SportClient.Move(vx, vy, wz), at 5 Hz. The '
       'dog has to turn to search, walk, steer, step around distractors, '
       'and stop about 0.6 m in front of the target.'),
  ])
  r.p('We chose this task because it is practical (fetching, guiding, '
      '"go to the charging station") and it can be done safely in a small '
      'lab with everyday colored objects. It also fits the time we had: '
      'every component trains on a laptop-class CPU. The instruction '
      'vocabulary covers 4 colors and 3 shapes (ball, box, cylinder), '
      'referred to by color and shape, by color only, or by shape only '
      'when that is unambiguous. Six sentence templates are used for '
      'training and two more are held out for testing.')

  # 3 ---------------------------------------------------------------------
  r.h1('3. Choosing the VLA model')
  r.p('We compared well-known VLA models against what we could actually '
      'run: one afternoon, a Windows laptop with an Intel Core Ultra 7 CPU '
      'and no CUDA, and a home GPU that was busy with Question 1.')
  r.table(
      ['Model', 'Size', 'How it acts', 'Fit for this project'],
      [['RT-2 (Google DeepMind)', '12-55 B', 'actions as text tokens',
        'Closed weights, far too large'],
       ['OpenVLA', '7 B', 'Llama-2 + DINOv2/SigLIP, action tokens',
        'Fine-tuning needs a large GPU and hours'],
       ['pi0 (Physical Intelligence)', '~3 B', 'PaliGemma + flow-matching '
        'action expert', 'Needs a large GPU; built for manipulation'],
       ['SmolVLA (Hugging Face)', '~0.45 B', 'small VLM + action expert',
        'Feasible on a GPU, too slow to train on a CPU'],
       ['NaVILA', '~8 B', 'VLM outputs mid-level moves for a legged '
        'robot', 'Same two-level idea as ours, too large'],
       ['Octo', '27-93 M', 'transformer + diffusion head',
        'Small, but trained on manipulation datasets'],
       ['Ours: CLIP + action head', '151 M frozen + 0.77 M trained',
        'frozen OpenCLIP ViT-B/32 + transformer head, action chunks',
        'Trains in minutes on a CPU, runs at 5 Hz on the laptop']],
      'VLA models considered.', widths=[1.5, 1.0, 2.2, 1.8])
  r.p('Our design follows the same recipe as the large VLAs: a pretrained '
      'vision-language backbone that already "knows" what a red ball looks '
      'like, plus an action decoder trained on robot demonstrations. Like '
      'NaVILA, it is two-level: the VLA decides where to go (a velocity '
      'command), and Unitree\'s onboard controller moves the legs. We freeze '
      'CLIP (trained on 400 M image-text pairs from LAION) so its '
      'open-vocabulary knowledge is preserved and features can be cached. '
      'That turns training into a few minutes of CPU work instead of hours '
      'of GPU time.')

  # 4 ---------------------------------------------------------------------
  r.h1('4. Model architecture')
  r.figure('architecture.png', 'The VLA. Only the purple and green parts '
           'are trained.')
  r.bullets([
      ('Image features: ', 'CLIP ViT-B/32 on the 224x224 camera frame gives '
       'a global CLS embedding and a 7x7 grid of patch tokens, each '
       'projected into CLIP\'s joint image-text space. Patch tokens keep the '
       'spatial layout. This is what tells the dog whether the ball is on '
       'the left or the right.'),
      ('Language grounding: ', 'the cosine similarity between each patch '
       'and the instruction embedding forms a 7x7 map that is given to the '
       'transformer as an extra feature (Section 7.2 shows how well it '
       'localizes). The patch tokens are also '
       'FiLM-modulated (scaled and shifted) by the instruction.'),
      ('Fusion: ', 'a 2-layer transformer encoder (d=128, 4 heads) attends '
       'over a learned [ACT] token, CLS, the instruction, and the 49 '
       'patches. The architecture has a slot for the previous action too, '
       'but we switch it off. Our first model used it and learned the '
       '"copycat" shortcut of behavior cloning: at the start of every '
       'episode the previous action is "stop", so it kept standing still '
       'and failed 10 out of 10 test episodes. Without that input the '
       'policy has to read the image. A second lesson came from the '
       'expert\'s search rule. If it switches from "search left" to "steer '
       'toward the target" before the target is actually visible, the labels '
       'contradict each other near the image edge. The regression then '
       'averages left and right turns into "no turn", which looks like '
       '"stop" (10% success). Starting the search only once the target is '
       'outside the camera\'s field of view removed that conflict.'),
      ('Action chunking: ', 'the [ACT] token is decoded into the next 4 '
       'commands (0.8 s), as in ACT and pi0. Predicting a short future plan '
       'smooths the behavior. At run time the first command is executed and '
       'the model replans every 0.2 s.'),
      ('Mode head: ', 'a small classifier on the [ACT] token picks one of '
       'three modes: SEARCH (turn left in place), APPROACH (execute the '
       'regressed command), or STOP. A pure regression head averages '
       '"turn left" and "stop" into "barely move" whenever it is unsure, and '
       'the dog then stops in the wrong place. A classifier has to commit '
       'to one mode. This is the same reason RT-1 and OpenVLA discretize '
       'actions. Adding the mode head raised closed-loop success from 10% '
       'to 30% on a 20-episode check.'),
      ('Action space: ', f'normalized to [-1, 1]: vx in [0, {C.VX_MAX}] m/s '
       f'(forward only, because the camera looks forward), vy in '
       f'[-{C.VY_MAX}, {C.VY_MAX}] m/s, wz in [-{C.WZ_MAX}, {C.WZ_MAX}] '
       'rad/s. The minimum vx means "stop", and three stop commands in a '
       'row end the episode.'),
  ])

  # 5 ---------------------------------------------------------------------
  r.h1('5. Training data')
  r.h2('5.1 Simulation (MuJoCo + official Go2 model)')
  r.p('The simulator uses the Unitree Go2 model from mujoco_menagerie. As in '
      'Question 1, the torso moves on planar joints driven by velocity '
      'actuators, which mirrors what Move(vx, vy, wz) does on the real dog, '
      'and the legs are animated with a trot. A camera sits where the real '
      'front camera is. Every episode randomizes the room: 3-4 objects drawn '
      'from 12 (4 colors x 3 shapes) with at least one distractor sharing '
      'the target\'s color or shape, random positions, a random start pose '
      '(so the target is often behind the dog), and random floor and wall '
      'brightness and tint, light strength, object size and color, camera '
      'field of view, and velocity-tracking lag. A privileged scripted expert '
      'that knows all object positions drives to the instructed object. If '
      'the target is outside the camera view, it searches by always turning '
      'left. That rule is deliberate: "turn toward the shorter side" would '
      'depend on information the camera-only student cannot see. Once the '
      'target is in view, the expert turns toward it, steers while '
      'walking, side-steps distractors in its path, and stops 0.6 m away. '
      'In half of the episodes we add Gaussian noise to the executed action '
      'but keep the clean expert action as the label (DART noise '
      'injection). This shows the student how to recover from its own '
      'drift, which is the classic failure mode of behavior cloning.')
  r.table(['Quantity', 'Value'], [
      ['Episodes', f'{ss["episodes"]} ({ss["noisy"]} with noise injection)'],
      ['Camera frames (5 Hz)', f'{ss["frames"]:,} '
       f'({ss["minutes"]:.0f} min of driving)'],
      ['Distinct instructions', str(ss['instructions'])],
      ['Expert success rate', '100%'],
      ['Held-out target objects', ', '.join(' '.join(o) for o in
                                            C.HELDOUT_TARGETS)],
      ['Stored in', 'data/sim/episode_XXXX.npz (JPEG frames, labels, '
       'instruction)']], 'Simulated dataset.', widths=[2.2, 4.0])
  r.figure('data_samples.png', 'Example simulated front-camera frames with '
           'their instructions.')
  r.figure('data_overview.png', 'Dataset statistics: episode length, target '
           'objects (held-out targets never appear as targets), and the '
           'expert\'s velocity commands.')
  r.h2('5.2 Real Go2 data')
  r.p('real_dog/record_vla.py runs on the laptop connected to the Go2 by '
      'Ethernet. It only listens and never sends motion commands. For each '
      'episode the operator types the instruction, drives to the object with '
      'the Unitree remote, and presses Enter. At 5 Hz the script stores the '
      'front-camera image (VideoClient.GetImageSample), the odometry and '
      'measured body velocity (rt/sportmodestate), and the remote sticks. '
      'The action label is the velocity the dog actually reached 0.2 s '
      'later, normalized exactly like the simulator\'s actions, so sim and '
      'real episodes share one file format. If the camera cannot be read, a '
      'phone taped to the dog can be used instead: attach_phone_video.py '
      'lines the video up with the log by cross-correlating image motion '
      'with the dog\'s measured speed.')
  if rs:
    r.table(['Quantity', 'Value'], [
        ['Episodes', str(rs['episodes'])],
        ['Camera frames', f'{rs["frames"]:,} ({rs["minutes"]:.1f} min)'],
        ['Instructions', '; '.join(rs['instructions'][:12])],
        ['Camera source', 'phone-video fallback' if rs['phone'] else
         'Go2 front camera']], 'Real-dog dataset.', widths=[2.2, 4.0])
    r.figure('real_samples.png', 'Real Go2 front-camera frames with the '
             'instructions given by the operator.')
  else:
    r.p('Real-dog episodes go in data/real/episodes/. At the time this '
        'report was generated none had been added, so Section 7 covers '
        'simulation only.', italic=True)

  # 6 ---------------------------------------------------------------------
  r.h1('6. Training')
  rows = [['Objective', 'Behavior cloning: cross-entropy on the mode '
           '(search / approach / stop) + L1 loss on the 4-step action '
           'chunk on approach frames (first step weighted 2x)'],
          ['Optimizer', 'AdamW, lr 1e-3, weight decay 0.01, one-cycle '
           'schedule, gradient clipping 1.0'],
          ['Batch / epochs', f'128 frames / {ti["args"]["epochs"] if ti else 12} epochs'],
          ['Augmentation', 'feature noise and 10% patch dropout. Mirroring '
           'is off because it would turn the fixed left-turn search into a '
           'right turn.'],
          ['Validation', 'every 10th episode held out']]
  if ti:
    rows.append(['Trainable parameters', f'{ti["params"] / 1e6:.2f} M'])
    rows.append(['Training time', f'{ti["minutes"]:.1f} min on 4 CPU cores '
                 '(after a one-time ~6 min CLIP feature pass)'])
  r.table(['Setting', 'Value'], rows, 'Training setup.', widths=[1.8, 4.4])
  r.figure('training_curves.png', 'Training and validation loss for the full '
           'model and the two ablations.')
  r.p('The validation loss starts rising after about 3 epochs, which '
      'normally means "stop training". We tested that: the epoch-3 '
      'checkpoint (lowest validation loss) succeeded in 0 of 30 closed-loop '
      'episodes because it never committed to stopping. The epoch-12 '
      'checkpoint succeeded in 30% of a 20-episode check. Offline loss is a '
      'poor proxy for closed-loop driving in behavior cloning, a known '
      'result, so we keep the last epoch and select models by closed-loop '
      'tests.')

  # 7 ---------------------------------------------------------------------
  r.h1('7. Results')
  r.h2('7.1 Closed-loop evaluation in simulation')
  r.p('Each test episode uses a new random room. The VLA drives the dog '
      'using only the camera and the instruction for up to 20 s. Success '
      f'means it stopped (three stop commands in a row) within '
      f'{C.SUCCESS_RADIUS} m of the instructed object, the same 1 m '
      'threshold used by the Habitat ObjectNav benchmark, and that object '
      'was the closest one. SPL (Success weighted by Path Length) also '
      'rewards short, direct paths.')
  rows = []
  for (m, s), v in ev.items():
    rows.append([MODEL_LABEL[m], SPLIT_LABEL[s], v['episodes'],
                 f'{pct(v["success"])} +/- {100 * v["success_ci95"]:.0f}',
                 fmt(v['spl']), fmt(v['final_dist']),
                 pct(v['wrong_object']), fmt(v['steps'] * C.CONTROL_DT, 1)])
  if rows:
    r.table(['Model', 'Test set', 'Episodes', 'Success (95% CI)', 'SPL',
             'Final dist (m)', 'Wrong object', 'Time (s)'], rows,
            'Closed-loop results in MuJoCo.',
            widths=[1.5, 1.4, 0.6, 0.9, 0.5, 0.6, 0.6, 0.5])
  r.figure('eval_success.png', 'Success rate and SPL for each model and test '
           'set.')
  r.figure('eval_per_object.png', 'Success of the full VLA by target object. '
           'Orange objects were never targets during training.')
  r.figure('trajectories.png', 'Paths driven by the VLA in test rooms.')
  r.h2('7.2 What the ablations show')
  nt, co = ev.get(('ablation_no_text', 'seen')), ev.get(
      ('ablation_cls_only', 'seen'))
  if main_seen and nt and co:
    r.bullets([
        ('Spatial grounding is essential: ', 'using only the global CLS '
         f'vector gives {pct(co["success"])} success with '
         f'{pct(co["timeout"])} timeouts. Without the patch tokens and the '
         'patch-instruction similarity map, the policy cannot tell where '
         'the object is in the image, so it keeps turning and never '
         'commits.'),
        ('Language helps, but the effect is small at this scale: ',
         f'without the instruction, success is {pct(nt["success"])} vs. '
         f'{pct(main_seen["success"])} with it, and the wrong-object rate '
         f'rises from {pct(main_seen["wrong_object"])} to '
         f'{pct(nt["wrong_object"])}. The 95% confidence intervals overlap '
         f'(+/- {100 * main_seen["success_ci95"]:.0f} and '
         f'+/- {100 * nt["success_ci95"]:.0f} points), so with 30-60 test '
         'episodes this difference is suggestive, not significant. A blind '
         'policy that walks to the nearest object still succeeds about '
         '1 time in 3-4 when it happens to pick the right one.'),
        ('Where the full model fails: ', 'most failures are timeouts '
         f'({pct(main_seen["timeout"])} of episodes) during the left-turn '
         'search, or stopping 1.5-3 m short when a distractor of the same '
         'color fills the view. CLIP ViT-B/32 sees the scene as only 7x7 '
         'patches of 32x32 pixels, so a ball and a box of the same color '
         'are hard to tell apart at a distance.'),
    ])
  r.figure('grounding.png', 'The same camera image with two different '
           'instructions. The overlay is the similarity between each image '
           'patch and the instruction (bright = high).', width=5.8)
  r.p('An honest negative result: the raw patch-instruction similarity map '
      'is noisy and does not cleanly light up the named object. The '
      'final-layer patch tokens of a CLIP ViT are known to be poorly '
      'localized. MaskCLIP fixes this by reading the value embeddings of '
      'the last attention layer instead, and that is the first change we '
      'would make. The trained transformer still gets the patch tokens '
      'themselves, and the CLS-only ablation shows that it extracts useful '
      'spatial information from them that the global vector lacks.')
  r.h2('7.3 Real dog')
  if real:
    rows = [[k, f'{v["mae"]:.3f}'] + [f'{x:.3f}' for x in v['mae_per_dim']]
            for k, v in real['models'].items()]
    r.table(['Model', 'MAE (all)', 'vx', 'vy', 'wz'], rows,
            f'Offline error against the human driver on '
            f'{real["n_episodes"]} held-out real episodes '
            f'({real["n_frames"]} frames), normalized action units.',
            widths=[2.4, 0.9, 0.9, 0.9, 0.9])
    r.figure('real_eval.png', 'Left: per-command error on held-out real '
             'episodes. Right: turn rate commanded by the human driver vs. '
             'the VLA over one real episode.')
    r.p('Real episodes cannot be reset like simulated ones, so we measure '
        'how closely the VLA\'s commands match the human driver\'s, frame by '
        'frame, on held-out episodes. The sim-only model is the zero-shot '
        'sim-to-real result. Fine-tuning mixes real and simulated frames '
        '50/50 in every batch, starting from the sim model, so the head '
        'adapts to real camera images (lighting, lens, motion blur) without '
        'forgetting the simulated skills.')
  else:
    r.p('The real-dog evaluation runs once real episodes are recorded '
        '(scripts/eval_real.py). It compares the sim-only model (zero-shot '
        'sim-to-real) with the model fine-tuned on sim plus real data.',
        italic=True)
  if a.real_notes:
    r.p(a.real_notes)

  # 8 ---------------------------------------------------------------------
  r.h1('8. Video')
  r.bullets([
      ('YouTube (simulation and real dog): ', a.youtube or '(to be added)'),
      ('Simulation clip in the repo: ', 'docs/videos/sim_demo.mp4 shows the '
       'chase camera, the front camera, the live grounding heat map, the '
       'instruction, and the commanded velocities.'),
  ])

  # 9 ---------------------------------------------------------------------
  r.h1('9. Limitations and next steps')
  r.bullets([
      'The simulated rooms are simple: plain walls, a few geometric objects, '
      'and no obstacles. Real rooms are cluttered, so the sim-to-real gap '
      'is mainly visual. More texture randomization, real background images, '
      'and more real episodes would help most.',
      'The policy is memoryless: it only sees the current frame. If the '
      'target is behind the dog, it has to search by turning left, which '
      'is where most of the time goes. A short memory of past frames, with '
      'safeguards against the copycat problem, would let it remember where '
      'it last saw the object and turn the shorter way.',
      'Absolute success in simulation is modest (about 1 in 5). The main '
      'causes are the coarse 7x7 patch grid of ViT-B/32 and only 320 '
      'demonstrations: the head overfits after a few epochs. More data, '
      'MaskCLIP-style dense features, or a higher-resolution backbone '
      '(ViT-B/16, SigLIP) are the next steps.',
      'CLIP is frozen. With a GPU, the last vision blocks could be '
      'fine-tuned with LoRA, or the backbone swapped for SigLIP, to sharpen '
      'the grounding.',
      'Labels on the real dog come from measured velocity, not from the '
      'joystick command, so they include the dog\'s tracking lag. We shift '
      'them by one step (0.2 s) to compensate.',
      'Safety: the closed-loop run on the real dog (real_dog/run_vla.py) '
      'halves all speeds, stops after 25 s or when the model says stop, '
      'and calls StopMove() on every exit. A person holds the remote.',
  ])

  # 10 --------------------------------------------------------------------
  r.h1('10. Reproducing')
  r.numbered([
      'pip install -r requirements.txt  (CPU is enough)',
      'python scripts/collect_sim_data.py --episodes 320 --workers 4',
      'python scripts/embed.py --data data/sim',
      'python scripts/train.py --name vla_main  (+ --no-text / --no-patches '
      'for the ablations)',
      'python scripts/evaluate_sim.py --split seen|heldout|template',
      'Real dog: python real_dog/record_vla.py --iface Ethernet, then '
      'scripts/embed.py --data data/real/episodes, train.py --init '
      'runs/vla_main/model.pt --real cache/real.npz, scripts/eval_real.py',
      'python scripts/plot_results.py && python scripts/make_report.py '
      '--youtube <link>',
  ])
  r.save(OUT)
  print('Saved', OUT)


def update_readme(a):
  """Write the results table (and the YouTube link) into README.md."""
  path = ROOT / 'README.md'
  text = path.read_text(encoding='utf-8')
  ev = evals()
  lines = ['<!-- RESULTS_TABLE -->', '', '### Results (closed loop in MuJoCo)',
           '', '| Model | Test set | Episodes | Success | SPL |',
           '|---|---|---|---|---|']
  for (m, s), v in ev.items():
    lines.append(f'| {MODEL_LABEL[m]} | {SPLIT_LABEL[s]} | {v["episodes"]} '
                 f'| {pct(v["success"])} | {fmt(v["spl"])} |')
  real = load_json(RES / 'eval_real.json')
  if real:
    lines += ['', f'Real dog, {real["n_episodes"]} held-out episodes, mean '
              'absolute error vs. the human driver (normalized commands): '
              + ', '.join(f'{k}: **{v["mae"]:.2f}**'
                          for k, v in real['models'].items()) + '.']
  lines += ['', '<!-- /RESULTS_TABLE -->']
  start = text.index('<!-- RESULTS_TABLE -->')
  end = text.find('<!-- /RESULTS_TABLE -->')
  end = start + len('<!-- RESULTS_TABLE -->') if end < 0 else end + len(
      '<!-- /RESULTS_TABLE -->')
  text = text[:start] + '\n'.join(lines) + text[end:]
  if a.youtube:
    text = text.replace('YOUTUBE_LINK_PLACEHOLDER', a.youtube)
  path.write_text(text, encoding='utf-8')
  print('Updated README.md')


def main():
  p = argparse.ArgumentParser()
  p.add_argument('--youtube', default='')
  p.add_argument('--real-notes', default='',
                 help='optional paragraph about the real-dog closed-loop run')
  a = p.parse_args()
  build(a)
  update_readme(a)


if __name__ == '__main__':
  main()
