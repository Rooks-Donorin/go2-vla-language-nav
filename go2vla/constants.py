"""Every number that defines the VLA task, in one place.

The simulator, the expert, the model, the real-dog recorder and the
real-dog deploy script all import from here, so they can never disagree
about, say, how an action in [-1, 1] maps to a velocity in m/s.
"""

import numpy as np

# ---------------------------------------------------------------------------
# Timing. The VLA runs at 5 Hz: one CLIP forward pass on a laptop CPU takes
# ~40-80 ms, and the Go2 front camera (VideoClient RPC) delivers ~5-15 fps.
# ---------------------------------------------------------------------------
CONTROL_HZ = 5
CONTROL_DT = 1.0 / CONTROL_HZ
PHYSICS_DT = 0.005
SUBSTEPS = int(round(CONTROL_DT / PHYSICS_DT))    # 40 physics steps / action
EPISODE_STEPS = 100                               # 20 s time limit

# ---------------------------------------------------------------------------
# Actions: 3 numbers in [-1, 1] -> SportClient.Move(vx, vy, wz)
#   a0 -> vx = (a0 + 1) * 0.3   in [0, 0.6] m/s   (a0 = -1 means "stop")
#   a1 -> vy = 0.3 * a1         in [-0.3, 0.3] m/s
#   a2 -> wz = 0.8 * a2         in [-0.8, 0.8] rad/s
# Forward-only on purpose: the camera looks forward, so the policy never
# walks backwards into something it cannot see.
# ---------------------------------------------------------------------------
ACTION_DIM = 3
VX_MAX, VY_MAX, WZ_MAX = 0.6, 0.3, 0.8
CHUNK = 4            # the model predicts the next 4 actions (action chunking)


def action_to_command(action):
  a = np.clip(np.asarray(action, np.float64), -1.0, 1.0)
  return np.stack([(a[..., 0] + 1.0) * (VX_MAX / 2.0),
                   a[..., 1] * VY_MAX, a[..., 2] * WZ_MAX], -1)


def command_to_action(command):
  c = np.asarray(command, np.float64)
  a = np.stack([c[..., 0] / (VX_MAX / 2.0) - 1.0,
                c[..., 1] / VY_MAX, c[..., 2] / WZ_MAX], -1)
  return np.clip(a, -1.0, 1.0).astype(np.float32)


# ---------------------------------------------------------------------------
# Camera. The Go2 front camera sits in the head, ~0.30 m above the ground,
# and returns 1280x720 (16:9) JPEGs. We store frames at 16:9 and the model
# squashes every frame (sim and real alike) to 224x224 for CLIP.
# ---------------------------------------------------------------------------
CAM_W, CAM_H = 192, 108          # stored sim frame size (16:9)
CAM_FOVY = 62.0                  # degrees -> ~96 deg horizontal
CAM_POS = (0.30, 0.0, 0.05)      # relative to the torso (base) frame
REAL_STORE_W, REAL_STORE_H = 320, 180   # stored real frame size
MODEL_IMG = 224

# ---------------------------------------------------------------------------
# World
# ---------------------------------------------------------------------------
ARENA_HALF = 3.5                 # 7 m x 7 m room
BASE_HEIGHT = 0.30
SUCCESS_RADIUS = 1.0             # stop within 1 m of the target (Habitat ObjectNav uses 1.0 m)
STOP_RADIUS = 0.60               # the expert stops here (object centre)
COLORS = {
    'red': (0.85, 0.12, 0.12),
    'blue': (0.12, 0.30, 0.90),
    'green': (0.10, 0.65, 0.20),
    'yellow': (0.95, 0.80, 0.10),
}
SHAPES = ('ball', 'box', 'cylinder')
OBJECTS = [(c, s) for c in COLORS for s in SHAPES]    # 12 objects in the pool
# Held out of training as a *target* (still appears as a distractor), to test
# whether the model composes "yellow" + "cylinder" it never had to reach.
HELDOUT_TARGETS = [('yellow', 'cylinder'), ('blue', 'ball')]
