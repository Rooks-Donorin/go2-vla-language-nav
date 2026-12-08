"""go2vla: a compact Vision-Language-Action model for the Unitree Go2.

Task: language-guided object navigation ("walk to the red ball").
Model: frozen OpenCLIP ViT-B/32 (vision + text) + a small trained
transformer action head that outputs SportClient.Move(vx, vy, wz).

Modules:
  constants.py   every number that defines the task
  language.py    instruction templates (train / held-out)
  scene.py       MuJoCo scene: Go2 (mujoco_menagerie) + room + object pool
  gait.py        trot animation for the legs (visual only)
  env.py         Go2LangNavEnv: reset()/step(), front-camera images
  expert.py      scripted expert that produces the demonstrations
  episodes.py    episode .npz format shared by sim and real-dog data
  clip_backbone.py  loads OpenCLIP and extracts patch + text features
  model.py       the VLA action head
"""
