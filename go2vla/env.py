"""Go2LangNavEnv: language-conditioned object navigation in MuJoCo.

Each episode: a 7 m x 7 m room with 3-4 colored objects (balls, boxes,
cylinders), the Go2 at a random pose, and an instruction such as
"walk to the red ball". The policy sees only what the real dog would give
it: the front-camera image, the instruction text and its own last action.

step(action): action in [-1, 1]^3 -> Move(vx, vy, wz) for 0.2 s (5 Hz).
Success = the dog stops (commands ~zero) within SUCCESS_RADIUS of the
instructed object, and that object is the closest one.
"""

import mujoco
import numpy as np

from . import constants as C
from . import gait
from . import language
from . import scene


class Go2LangNavEnv:

  def __init__(self, seed=None, n_objects=(3, 4), heldout=False,
               heldout_template=False, randomize=True):
    self.rng = np.random.default_rng(seed)
    self.n_objects = n_objects
    self.heldout = heldout                    # target = a held-out object
    self.heldout_template = heldout_template  # instruction = new phrasing
    self.randomize = randomize
    self.model = scene.build_model()
    self.data = mujoco.MjData(self.model)
    m = self.model
    self.base_qpos = [m.joint(n).qposadr[0] for n in
                      ('base_x', 'base_y', 'base_yaw')]
    self.base_qvel = [m.joint(n).dofadr[0] for n in
                      ('base_x', 'base_y', 'base_yaw')]
    self.leg_qpos = np.array([m.joint(n).qposadr[0] for n in scene.LEG_JOINTS])
    self.leg_qvel = np.array([m.joint(n).dofadr[0] for n in scene.LEG_JOINTS])
    self.obj_body = {o: m.body(scene.obj_name(*o)).id for o in C.OBJECTS}
    self.obj_geom = {o: m.body_geomadr[self.obj_body[o]] for o in C.OBJECTS}
    self.base_geom_size = m.geom_size.copy()
    self.base_rbound = m.geom_rbound.copy()
    self.base_mat_rgba = m.mat_rgba.copy()
    self.floor_mat = m.material('floor').id
    self.wall_mat = m.material('wall').id
    self.cam_id = m.camera('front_cam').id
    self.base_cam_fovy = float(m.cam_fovy[self.cam_id])
    self.light_id = m.light('sun').id
    mujoco.mj_forward(m, self.data)
    full = np.zeros((m.nv, m.nv))
    mujoco.mj_fullM(m, full, self.data.qM)
    self.base_inertia = np.diag(full)[self.base_qvel].copy()
    self._renderers = {}

  # ------------------------------------------------------------------ reset
  def reset(self, target=None, instruction=None):
    m, d, rng = self.model, self.data, self.rng
    mujoco.mj_resetData(m, d)
    self._randomize_appearance()

    # Choose the objects in the scene and the target.
    pool = list(C.OBJECTS)
    if target is None:
      allowed = [o for o in pool if (o in C.HELDOUT_TARGETS) == self.heldout]
      target = allowed[rng.integers(len(allowed))]
    n = rng.integers(self.n_objects[0], self.n_objects[1] + 1)
    others = [o for o in pool if o != target]
    # Prefer distractors that share a color or a shape with the target, so
    # the instruction really matters.
    weights = np.array([2.0 if (o[0] == target[0] or o[1] == target[1])
                        else 1.0 for o in others])
    idx = rng.choice(len(others), n - 1, replace=False,
                     p=weights / weights.sum())
    self.objects = [target] + [others[i] for i in idx]
    self.target = target

    # Place objects with >= 1.3 m spacing, then the dog >= 1.5 m from all.
    lim = C.ARENA_HALF - 0.5
    pts = []
    while len(pts) < len(self.objects):
      p = rng.uniform(-lim, lim, 2)
      if all(np.linalg.norm(p - q) > 1.3 for q in pts):
        pts.append(p)
    self.obj_pos = {o: p for o, p in zip(self.objects, pts)}
    for o in C.OBJECTS:
      b = self.obj_body[o]
      if o in self.obj_pos:
        scale = self._scale.get(o, 1.0)
        z = scene.OBJ_HALF_HEIGHT[o[1]] * scale
        m.body_pos[b] = (*self.obj_pos[o], z)
      else:
        m.body_pos[b] = scene.PARK + (C.OBJECTS.index(o) * 2, 0, 0)
    while True:
      start = rng.uniform(-lim - 0.2, lim + 0.2, 2)
      if all(np.linalg.norm(start - q) > 1.5 for q in pts):
        break
    d.qpos[self.base_qpos] = (start[0], start[1], rng.uniform(-np.pi, np.pi))
    d.qpos[self.leg_qpos] = gait.leg_angles(0.0, 0.0, 0.0)
    self.gait_phase = 0.0
    tau = rng.uniform(0.15, 0.35) if self.randomize else 0.25
    kv = self.base_inertia / tau
    for i in range(3):
      m.actuator_gainprm[i, 0] = kv[i]
      m.actuator_biasprm[i, 2] = -kv[i]
    mujoco.mj_forward(m, d)

    self.instruction = instruction or language.make_instruction(
        target, self.objects, rng, self.heldout_template)
    self.t = 0
    self.stopped_steps = 0
    self.prev_action = np.array([-1, 0, 0], np.float32)
    self.path_length = 0.0
    self.start_dist = self.target_distance()
    return self.observation()

  def _randomize_appearance(self):
    m, rng = self.model, self.rng
    m.geom_size[:] = self.base_geom_size
    m.geom_rbound[:] = self.base_rbound
    m.mat_rgba[:] = self.base_mat_rgba
    self._scale = {}
    if not self.randomize:
      return
    # Floor / wall brightness and tint, light strength, object size and
    # color jitter, camera field of view: cheap domain randomization that
    # helps the frozen CLIP features transfer to a real room.
    m.mat_rgba[self.floor_mat, :3] = np.clip(
        rng.uniform(0.5, 1.4) * rng.uniform(0.8, 1.2, 3), 0, 1.6)
    m.mat_rgba[self.wall_mat, :3] = rng.uniform(0.55, 1.0) * rng.uniform(
        0.85, 1.0, 3)
    m.light_diffuse[self.light_id] = rng.uniform(0.35, 0.8, 1).repeat(3)
    for o in C.OBJECTS:
      g = self.obj_geom[o]
      s = rng.uniform(0.8, 1.25)
      self._scale[o] = s
      m.geom_size[g] = self.base_geom_size[g] * s
      m.geom_rbound[g] = self.base_rbound[g] * s
    for color in C.COLORS:
      mid = m.material(f'mat_{color}').id
      m.mat_rgba[mid, :3] = np.clip(
          self.base_mat_rgba[mid, :3] + rng.normal(0, 0.05, 3), 0, 1)
    m.cam_fovy[self.cam_id] = self.base_cam_fovy + rng.uniform(-6, 6)

  # ------------------------------------------------------------------- step
  def step(self, action):
    m, d = self.model, self.data
    action = np.clip(np.asarray(action, np.float32), -1, 1)
    cmd = C.action_to_command(action)
    if self.randomize:
      cmd = cmd + self.rng.normal(0, 0.02, 3)
    p0 = self.position()
    for _ in range(C.SUBSTEPS):
      yaw = d.qpos[self.base_qpos[2]]
      c, s = np.cos(yaw), np.sin(yaw)
      d.ctrl[0] = c * cmd[0] - s * cmd[1]
      d.ctrl[1] = s * cmd[0] + c * cmd[1]
      d.ctrl[2] = cmd[2]
      speed = float(np.hypot(cmd[0], cmd[1]))
      moving = speed > 0.05 or abs(cmd[2]) > 0.1
      self.gait_phase += 2 * np.pi * gait.TROT_HZ * C.PHYSICS_DT * moving
      d.qpos[self.leg_qpos] = gait.leg_angles(self.gait_phase, speed, cmd[2])
      d.qvel[self.leg_qvel] = 0.0
      mujoco.mj_step(m, d)
      # Keep the dog inside the room.
      lim = C.ARENA_HALF - 0.3
      for i in (0, 1):
        q = d.qpos[self.base_qpos[i]]
        if abs(q) > lim:
          d.qpos[self.base_qpos[i]] = np.sign(q) * lim
          d.qvel[self.base_qvel[i]] = 0.0
    self.path_length += float(np.linalg.norm(self.position() - p0))
    self.t += 1
    is_stop = cmd[0] < 0.08 and abs(cmd[1]) < 0.06 and abs(cmd[2]) < 0.12
    self.stopped_steps = self.stopped_steps + 1 if is_stop else 0
    self.prev_action = action
    done = self.stopped_steps >= 3 or self.t >= C.EPISODE_STEPS
    info = self.info()
    return self.observation(), done, info

  # ---------------------------------------------------------------- queries
  def info(self):
    dists = {o: np.linalg.norm(p - self.position())
             for o, p in self.obj_pos.items()}
    closest = min(dists, key=dists.get)
    success = (self.stopped_steps >= 3 and dists[self.target] <
               C.SUCCESS_RADIUS and closest == self.target)
    return dict(success=bool(success), dist=float(dists[self.target]),
                closest=closest, t=self.t, path_length=self.path_length,
                start_dist=self.start_dist)

  def observation(self):
    return dict(image=self.render_camera(), instruction=self.instruction,
                prev_action=self.prev_action.copy())

  def position(self):
    return self.data.qpos[self.base_qpos[:2]].copy()

  def yaw(self):
    return float(self.data.qpos[self.base_qpos[2]])

  def to_body(self, p):
    delta = np.asarray(p) - self.position()
    c, s = np.cos(self.yaw()), np.sin(self.yaw())
    return np.array([c * delta[0] + s * delta[1],
                     -s * delta[0] + c * delta[1]])

  def target_distance(self):
    return float(np.linalg.norm(self.obj_pos[self.target] - self.position()))

  # -------------------------------------------------------------- rendering
  def _renderer(self, w, h):
    key = (w, h)
    if key not in self._renderers:
      self._renderers[key] = mujoco.Renderer(self.model, h, w)
    return self._renderers[key]

  def render_camera(self, w=C.CAM_W, h=C.CAM_H):
    r = self._renderer(w, h)
    r.update_scene(self.data, camera='front_cam')
    return r.render().copy()

  def render_follow(self, w=640, h=360):
    r = self._renderer(w, h)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    p = self.position()
    cam.lookat[:] = (p[0], p[1], 0.25)
    cam.distance = 3.2
    cam.azimuth = np.rad2deg(self.yaw()) + 180 - 25
    cam.elevation = -28
    r.update_scene(self.data, camera=cam)
    return r.render().copy()

  def render_top(self, w=360, h=360):
    r = self._renderer(w, h)
    r.update_scene(self.data, camera='top')
    return r.render().copy()

  def close(self):
    for r in self._renderers.values():
      r.close()
    self._renderers = {}
