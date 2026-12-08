# Go2 VLA: language-guided object navigation for the Unitree Go2

ENG 6010 AI in Robotics, Final Exam, **Question 2 (Dog VLA Model Training)**.

> "walk to the red ball" -> front camera + instruction -> **VLA** -> `SportClient.Move(vx, vy, wz)`

**Video (simulation + real dog):**  
- Simulation, 5 random test episodes: https://youtu.be/i0sLwpikEYw  
- Simulation, selected successes: https://youtu.be/U6cBr07l9Yk  
- Real dog, Go2 front camera with VLA prediction vs. human driver: https://youtu.be/Hzv-Ex-6yDo

**Report:** [`docs/Go2_VLA_Language_Navigation_Report.docx`](docs/Go2_VLA_Language_Navigation_Report.docx)
**Clips in the repo:** [`docs/videos/sim_demo.mp4`](docs/videos/sim_demo.mp4) (5 random test episodes), [`docs/videos/sim_successes.mp4`](docs/videos/sim_successes.mp4) (selected successes), [`docs/videos/real_vla_overlay.mp4`](docs/videos/real_vla_overlay.mp4) (real Go2 camera, VLA vs. human driver)

<!-- RESULTS_TABLE -->

### Results (closed loop in MuJoCo)

| Model | Test set | Episodes | Success | SPL |
|---|---|---|---|---|
| VLA (full model) | New rooms, seen targets/phrasings | 60 | 22% | 0.21 |
| VLA (full model) | Held-out target objects | 30 | 17% | 0.14 |
| VLA (full model) | Unseen sentence phrasings | 30 | 13% | 0.12 |
| Ablation: no patch tokens (CLS only) | New rooms, seen targets/phrasings | 30 | 0% | 0.00 |
| Ablation: no language input | New rooms, seen targets/phrasings | 30 | 17% | 0.15 |

Real dog, 5 held-out episodes, mean absolute error vs. the human driver (normalized commands): Sim only (zero-shot): **0.50**, Sim + real fine-tune: **0.36**.

<!-- /RESULTS_TABLE -->

## 1. The task

The class example used a VLA for navigation. We made the goal something a
person would actually say to a robot dog: **"go to the &lt;color&gt; &lt;object&gt;"**.

* **Vision:** the target is only known from the Go2's front camera (no map, no lidar, no GPS goal).
* **Language:** each room has distractors that share the target's color *or* shape, so the instruction is needed to pick the right one. Instructions refer to the target by color + shape ("the red ball"), color only ("the green one"), or shape only ("the box") when that is unambiguous. Six sentence templates are used for training and two are held out.
* **Action:** 5 Hz velocity commands for the Go2's built-in locomotion controller. The dog has to search (turn), walk, steer, side-step distractors, and **stop** ~0.6 m in front of the target.

## 2. The model

We compared RT-2, OpenVLA (7B), pi0 (3B), SmolVLA (0.45B), NaVILA, and Octo
against our compute: one afternoon, a CPU-only laptop, and a GPU busy with Q1.
We built a **compact VLA with the same recipe as the big ones**: a pretrained
vision-language backbone plus an action decoder trained on robot
demonstrations.

![architecture](docs/figures/architecture.png)

| Part | What | Trainable |
|---|---|---|
| Vision | OpenCLIP **ViT-B/32** (LAION-400M): CLS + 7x7 patch tokens in CLIP space | frozen (88 M) |
| Language | OpenCLIP text encoder: instruction embedding | frozen (63 M) |
| Grounding | patch-instruction cosine similarity map (7x7) + FiLM on the patches | yes |
| Fusion | 2-layer transformer (d=128) over [ACT], CLS, TEXT, 49 patches (the previous-action input is off to avoid the copycat problem) | yes |
| Action | **mode head** (search / approach / stop, cross-entropy) + **action chunk**: the next 4 commands (vx, vy, wz) in [-1, 1] | yes |

About 0.77 M trainable parameters. Because CLIP is frozen, its features are
computed once (`scripts/embed.py`), and the head trains in minutes on a CPU.
Like NaVILA it is **two-level**: the VLA chooses the velocity, and Unitree's
controller moves the legs, which is exactly how `Move()` works on the real dog.

## 3. Repository layout

```
go2vla/                 the package
  constants.py          rates, action scaling, camera, objects (shared by sim and real)
  language.py           instruction templates (train / held-out)
  scene.py              MuJoCo scene: Go2 (mujoco_menagerie) + room + 12-object pool + head camera
  env.py                Go2LangNavEnv: reset()/step(), domain randomization, success check
  expert.py             privileged scripted expert (the demonstrator)
  episodes.py           .npz episode format, same for sim and real (JPEG frames + labels + instruction)
  clip_backbone.py      OpenCLIP loader + patch/text feature extraction
  model.py              the VLA head
scripts/
  collect_sim_data.py   expert demonstrations with DART noise injection -> data/sim/
  embed.py              CLIP features -> cache/<name>.npz
  train.py              behavior cloning (+ ablations, + sim/real fine-tuning)
  evaluate_sim.py       closed-loop evaluation in MuJoCo (seen / held-out object / unseen phrasing)
  eval_real.py          offline evaluation on held-out real-dog episodes
  grounding_examples.py heat-map examples for the report
  make_sim_video.py     docs/videos/sim_demo.mp4
  plot_results.py       every chart in docs/figures/
  make_report.py        the Word report (all numbers read from result files)
real_dog/
  record_vla.py         ONE command: record camera + instruction + velocity (listens only)
  attach_phone_video.py camera fallback: line up a phone video with the log
  run_vla.py            optional: the VLA drives the real dog (safety-limited)
  go2_io.py             SDK helpers (state, remote, front camera)
data/
  sim/                  320 simulated episodes (episode_XXXX.npz) + summary.json
  real/episodes/        real Go2 episodes (session_*/ep_XXX.npz)
runs/                   trained models + training curves
docs/                   report, figures, results JSON, video
```

## 4. Training data

**Simulation.** `scripts/collect_sim_data.py` builds random 7 x 7 m rooms with 3-4
of 12 objects (4 colors x 3 shapes), randomizes appearance (floor and wall tint,
light, object size and color, camera FOV, velocity lag), and lets a privileged
expert drive to the instructed object. When the target is out of view, the
expert always searches by turning left, a rule the camera-only student can learn. In half of the episodes the executed
action is noisy and the label stays clean (**DART**), so the student sees how
to recover from drift. Yellow cylinder and blue ball are **never targets** in
training, which tests compositional generalization.

Each `.npz` episode contains the JPEG front-camera frames, the normalized
action labels, the previous actions, the instruction, and metadata. Look at one:

```python
from go2vla.episodes import Episode
ep = Episode('data/sim/episode_0000.npz')
print(ep.instruction, len(ep), ep.action[:3])
img = ep.frame(0)          # HxWx3 uint8
```

**Real dog.** `real_dog/record_vla.py` (below) stores the same format, with the
real front camera and the measured body velocity (0.2 s ahead, to cancel
tracking lag) as the label.

## 5. Reproduce (CPU is enough)

```bash
pip install -r requirements.txt
export MUJOCO_GL=egl            # Linux headless (or osmesa); Windows needs nothing
python scripts/collect_sim_data.py --episodes 320 --workers 4      # ~15 min
python scripts/embed.py --data data/sim                             # ~6 min, downloads CLIP once (600 MB)
python scripts/train.py --name vla_main --d 128 --layers 2 --batch 128 --epochs 12 --lr 1e-3     # ~5 min
python scripts/train.py --name ablation_no_text --no-text --d 128 --layers 2 --batch 128 --epochs 12 --lr 1e-3
python scripts/train.py --name ablation_cls_only --no-patches --d 128 --layers 2 --batch 128 --epochs 12 --lr 1e-3
for s in seen heldout template; do python scripts/evaluate_sim.py --ckpt runs/vla_main/model.pt --split $s; done
python scripts/grounding_examples.py
python scripts/make_sim_video.py --split mixed --episodes 6
python scripts/make_real_video.py --max-episodes 6
python scripts/plot_results.py
python scripts/make_report.py --youtube https://youtu.be/XXXX
```

## 6. Real dog (Windows laptop, Ethernet to the Go2)

Use the Python 3.10 venv from Q1 (cyclonedds + unitree_sdk2_python) and add
`pip install pillow opencv-python`.

```powershell
python real_dog\record_vla.py --iface Ethernet --check   # state + saves data\real\camera_test.jpg
python real_dog\record_vla.py --iface Ethernet           # whole session, one command
```

For each episode: type the instruction (`go to the red ball`), press Enter,
drive to the object with the Unitree remote, stop ~0.5 m in front, and press
Enter again. Type `q` to finish. Vary the start pose (object ahead, left,
right, behind).

**Camera fallback.** If the script prints `!! Front camera failed`, keep
recording. Tape a phone to the dog facing forward in landscape, film the whole
session, then run:

```powershell
python real_dog\attach_phone_video.py --session data\real\episodes\session_XXXX --video C:\path\phone.mp4
```

It finds the time offset automatically by cross-correlating image motion with
the dog's measured speed (or pass `--offset`).

**Fine-tune and evaluate on real data:**

```bash
python scripts/embed.py --data data/real/episodes
python real_dog/relabel_real.py data/real/episodes/session_*   # only for sessions recorded with --velocity-frame odom
python scripts/train.py --name vla_real_ft --init runs/vla_main/model.pt --real cache/real.npz --batch 128 --epochs 4 --lr 3e-4
python scripts/eval_real.py --models "Sim only (zero-shot)=runs/vla_main/model.pt" "Sim + real fine-tune=runs/vla_real_ft/model.pt"
```

**Optional closed loop on the dog** (needs `pip install torch open_clip_torch`
on the laptop; clear 2 m around the dog and have someone hold the remote):

```powershell
python real_dog\run_vla.py --iface Ethernet --ckpt runs\vla_real_ft\model.pt --instruction "go to the red ball" --dry-run
python real_dog\run_vla.py --iface Ethernet --ckpt runs\vla_real_ft\model.pt --instruction "go to the red ball"
```

Speeds are halved, the run stops after 25 s, when the model says stop, or on
Ctrl+C, and `StopMove()` is always called.

## 7. Lessons learned (details in the report)

1. **Copycat problem.** With the previous action as an input, behavior cloning learned to repeat it. At the start of an episode that is "stop", so the dog never moved (0/10). The previous-action input is now off.
2. **Unlearnable labels.** An expert that turns toward the shorter side, or starts steering before the target is visible, gives labels the camera cannot explain. The regression then averages left and right turns into "no turn", which looks like "stop". The expert now searches left until the target is in view.
3. **Regression vs. a mode classifier.** A discrete search / approach / stop head commits to one behavior. It raised closed-loop success from 10% to 30% on a 20-episode check.
4. **Validation loss misled model selection.** The lowest-validation-loss checkpoint (epoch 3) scored 0/30 in closed loop. The last checkpoint is used.
5. **Check sensor frames against odometry.** `SportModeState.velocity` is already in the body frame on our dog. `real_dog/relabel_real.py` fixed the first recordings.

## 8. Credits

* Unitree Go2 MJCF model: [mujoco_menagerie](https://github.com/google-deepmind/mujoco_menagerie) (BSD-3, Unitree), vendored in `go2vla/assets/`.
* OpenCLIP ViT-B/32 LAION-400M weights: [mlfoundations/open_clip](https://github.com/mlfoundations/open_clip).
* Ideas: CLIP-based navigation (CoW, LM-Nav), action chunking (ACT, pi0), FiLM conditioning (RT-1), DART noise injection, NaVILA's two-level design for legged robots.
