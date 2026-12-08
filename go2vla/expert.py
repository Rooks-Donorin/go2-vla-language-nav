"""Scripted expert that produces the demonstrations (the "teacher").

The expert is privileged: it knows where every object is. The VLA student
only gets the camera image + instruction, and has to learn to reproduce the
expert's velocity commands from pixels and words (behavior cloning).

Behaviour: turn toward the target (turn in place if it is far off to the
side), walk forward while steering, side-step around a distractor that is in
the way, and stop STOP_RADIUS from the target.
"""

import numpy as np

from . import constants as C


def expert_command(env):
  """Return the physical command (vx, vy, wz) the expert would send now."""
  tgt = env.to_body(env.obj_pos[env.target])
  dist = float(np.hypot(*tgt))
  if dist < C.STOP_RADIUS:
    return np.zeros(3)
  bearing = float(np.arctan2(tgt[1], tgt[0]))
  wz = np.clip(1.6 * bearing, -C.WZ_MAX, C.WZ_MAX)
  if abs(bearing) > 0.6:
    vx = 0.0                                   # turn in place first
  else:
    vx = min(C.VX_MAX, 0.15 + 0.45 * (dist - C.STOP_RADIUS))
    vx *= max(0.0, np.cos(bearing)) ** 2
  vy = 0.0
  # Side-step around a distractor that sits between us and the target.
  for o, p in env.obj_pos.items():
    if o == env.target:
      continue
    q = env.to_body(p)
    if 0.0 < q[0] < min(1.2, dist) and abs(q[1]) < 0.5:
      side = -np.sign(q[1]) if abs(q[1]) > 1e-3 else 1.0
      vy = side * C.VY_MAX
      wz += side * 0.25
  return np.array([vx, vy, np.clip(wz, -C.WZ_MAX, C.WZ_MAX)])


def expert_action(env):
  return C.command_to_action(expert_command(env))
