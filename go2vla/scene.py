"""Build the MuJoCo scene: Unitree Go2 + room + a pool of colored objects.

The Go2 model is the official one from mujoco_menagerie (vendored under
go2vla/assets/unitree_go2, BSD-3, Unitree). As in our Q1 project we use it
for *high-level* control:

1. The free joint is replaced by planar joints (slide x, slide y, hinge yaw)
   driven by velocity actuators. That is what SportClient.Move(vx, vy, wz)
   gives you on the real dog: Unitree's onboard locomotion controller keeps
   the body level and tracks the commanded velocity. The VLA only decides
   the velocity, exactly as it will on the real robot.
2. The legs are animated with a trot (gait.py) so videos look like a dog.
3. A "front_cam" camera is attached to the head, where the real Go2's front
   camera is. Its images are the "V" in our VLA.

Objects (4 colors x 3 shapes = 12) live in a fixed pool; at reset the
randomizer moves the chosen 3-4 into the room and parks the rest far away.
"""

import pathlib
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from . import constants as C

ASSET_DIR = pathlib.Path(__file__).parent / 'assets' / 'unitree_go2'
PARK = np.array([60.0, 60.0, -5.0])
OBJ_SIZE = {'ball': 0.16, 'box': 0.15, 'cylinder': 0.14}   # radius/half-size
OBJ_HALF_HEIGHT = {'ball': 0.16, 'box': 0.15, 'cylinder': 0.22}

LEG_JOINTS = [f'{leg}_{part}_joint' for leg in ('FL', 'FR', 'RL', 'RR')
              for part in ('hip', 'thigh', 'calf')]


def obj_name(color, shape):
  return f'obj_{color}_{shape}'


def _patched_go2():
  tree = ET.parse(ASSET_DIR / 'go2.xml')
  root = tree.getroot()
  root.find('compiler').set('meshdir', str(ASSET_DIR / 'assets'))
  for default in root.iter('default'):
    if default.get('class') == 'collision':
      geom = default.find('geom')
      geom.set('contype', '0')
      geom.set('conaffinity', '0')
  base = root.find('worldbody').find('body')
  base.set('pos', f'0 0 {C.BASE_HEIGHT}')
  free = base.find('freejoint')
  idx = list(base).index(free)
  base.remove(free)
  for i, (name, typ, axis) in enumerate((
      ('base_x', 'slide', '1 0 0'), ('base_y', 'slide', '0 1 0'),
      ('base_yaw', 'hinge', '0 0 1'))):
    base.insert(idx + i, ET.Element('joint', dict(
        name=name, type=typ, axis=axis, damping='0', armature='0',
        frictionloss='0', limited='false')))
  # Head camera: looks along +x of the torso, tilted ~10 deg down.
  x, y, z = C.CAM_POS
  ET.SubElement(base, 'camera', {
      'name': 'front_cam', 'pos': f'{x} {y} {z}',
      'xyaxes': '0 -1 0 0.17 0 1', 'fovy': str(C.CAM_FOVY)})
  actuator = root.find('actuator')
  for child in list(actuator):
    actuator.remove(child)
  for name, limit in (('base_x', 300), ('base_y', 300), ('base_yaw', 60)):
    ET.SubElement(actuator, 'velocity', {
        'name': f'cmd_{name}', 'joint': name, 'kv': '100',
        'forcelimited': 'true', 'forcerange': f'{-limit} {limit}',
        'ctrllimited': 'false'})
  kf = root.find('keyframe')
  if kf is not None:
    root.remove(kf)
  return root


def build_xml():
  root = _patched_go2()
  root.set('model', 'go2_vla')
  root.find('option').set('timestep', str(C.PHYSICS_DT))
  visual = ET.SubElement(root, 'visual')
  visual.append(ET.fromstring(
      '<headlight diffuse="0.5 0.5 0.5" ambient="0.35 0.35 0.35" '
      'specular="0 0 0"/>'))
  visual.append(ET.fromstring('<global offwidth="1280" offheight="720"/>'))
  visual.append(ET.fromstring('<quality shadowsize="2048"/>'))
  asset = root.find('asset')
  asset.append(ET.fromstring(
      '<texture type="skybox" builtin="gradient" rgb1="0.85 0.87 0.9" '
      'rgb2="0.6 0.62 0.65" width="512" height="3072"/>'))
  asset.append(ET.fromstring(
      '<texture type="2d" name="floor" builtin="checker" mark="none" '
      'rgb1="0.55 0.55 0.55" rgb2="0.48 0.48 0.48" width="300" '
      'height="300"/>'))
  asset.append(ET.fromstring(
      '<material name="floor" texture="floor" texuniform="true" '
      'texrepeat="3 3" reflectance="0.05"/>'))
  asset.append(ET.fromstring('<material name="wall" rgba="0.8 0.8 0.78 1"/>'))
  for color, rgb in C.COLORS.items():
    asset.append(ET.fromstring(
        f'<material name="mat_{color}" rgba="{rgb[0]} {rgb[1]} {rgb[2]} 1" '
        f'specular="0.2"/>'))

  world = root.find('worldbody')
  world.insert(0, ET.fromstring(
      '<light name="sun" pos="1 -1 5" dir="-0.2 0.2 -1" directional="true" '
      'diffuse="0.6 0.6 0.6" castshadow="true"/>'))
  world.insert(1, ET.fromstring(
      '<geom name="floor" size="0 0 0.05" type="plane" material="floor" '
      'contype="0" conaffinity="0"/>'))
  a, t, h = C.ARENA_HALF, 0.05, 0.4
  for name, pos, size in (
      ('wall_n', (0, a + t, h), (a + 2 * t, t, h)),
      ('wall_s', (0, -a - t, h), (a + 2 * t, t, h)),
      ('wall_e', (a + t, 0, h), (t, a, h)),
      ('wall_w', (-a - t, 0, h), (t, a, h))):
    world.append(ET.fromstring(
        f'<geom name="{name}" type="box" pos="{pos[0]} {pos[1]} {pos[2]}" '
        f'size="{size[0]} {size[1]} {size[2]}" material="wall" '
        f'contype="0" conaffinity="0"/>'))
  for i, (color, shape) in enumerate(C.OBJECTS):
    r, hh = OBJ_SIZE[shape], OBJ_HALF_HEIGHT[shape]
    if shape == 'ball':
      g = f'type="sphere" size="{r}"'
    elif shape == 'box':
      g = f'type="box" size="{r} {r} {hh}"'
    else:
      g = f'type="cylinder" size="{r} {hh}"'
    world.append(ET.fromstring(
        f'<body name="{obj_name(color, shape)}" '
        f'pos="{PARK[0] + 2 * i} {PARK[1]} {PARK[2]}">'
        f'<geom {g} material="mat_{color}" contype="0" conaffinity="0"/>'
        f'</body>'))
  world.append(ET.fromstring(
      '<camera name="top" pos="0 0 9.5" xyaxes="1 0 0 0 1 0" fovy="45"/>'))
  return ET.tostring(root, encoding='unicode')


def build_model():
  return mujoco.MjModel.from_xml_string(build_xml())
