"""Shared Go2 I/O for the recorder and the deploy script (unitree_sdk2py).

* StateListener: SportModeState (odometry, velocity) + WirelessController
  (the handheld remote's sticks), received over DDS.
* FrontCamera: polls the Go2 front camera through VideoClient.GetImageSample()
  (returns one JPEG) in a background thread, keeping the latest frame.

Both only LISTEN. Nothing here sends a motion command.
"""

import io
import os
import threading
import time

import numpy as np
from PIL import Image


def init_dds(iface):
  from unitree_sdk2py.core.channel import ChannelFactoryInitialize
  if os.name == 'nt':
    os.makedirs('/tmp', exist_ok=True)     # the SDK logs to /tmp
  if iface:
    ChannelFactoryInitialize(0, iface)
  else:
    ChannelFactoryInitialize(0)


class StateListener:

  def __init__(self, velocity_frame='odom'):
    from unitree_sdk2py.core.channel import ChannelSubscriber
    from unitree_sdk2py.idl.unitree_go.msg.dds_ import (
        SportModeState_, WirelessController_)
    self.velocity_frame = velocity_frame
    self.lock = threading.Lock()
    self.state = None
    self.stick = np.zeros(4, np.float32)
    self.subs = []
    for topic, typ, cb in (('rt/sportmodestate', SportModeState_,
                            self._on_state),
                           ('rt/wirelesscontroller', WirelessController_,
                            self._on_stick)):
      s = ChannelSubscriber(topic, typ)
      s.Init(cb, 10)
      self.subs.append(s)

  def _on_state(self, msg):
    with self.lock:
      self.state = dict(pos=np.array(msg.position[:2], np.float64),
                        yaw=float(msg.imu_state.rpy[2]),
                        vel=np.array([msg.velocity[0], msg.velocity[1],
                                      msg.yaw_speed], np.float64))

  def _on_stick(self, msg):
    with self.lock:
      self.stick = np.array([msg.lx, msg.ly, msg.rx, msg.ry], np.float32)

  def sample(self):
    """Latest state with the velocity in the BODY frame, or None."""
    with self.lock:
      if self.state is None:
        return None
      s = {k: v.copy() if hasattr(v, 'copy') else v
           for k, v in self.state.items()}
      stick = self.stick.copy()
    if self.velocity_frame == 'odom':
      c, si = np.cos(s['yaw']), np.sin(s['yaw'])
      vx, vy = s['vel'][:2]
      s['vel'][:2] = (c * vx + si * vy, -si * vx + c * vy)
    s['stick'] = stick
    return s


class FrontCamera:
  """Background thread: keep the newest front-camera frame (JPEG bytes)."""

  def __init__(self, store_size=(320, 180)):
    from unitree_sdk2py.go2.video.video_client import VideoClient
    self.client = VideoClient()
    self.client.SetTimeout(3.0)
    self.client.Init()
    self.store_size = store_size
    self.lock = threading.Lock()
    self.latest = None          # (time, HxWx3 uint8 resized)
    self.frames = 0
    self.errors = 0
    self.running = True
    self.thread = threading.Thread(target=self._loop, daemon=True)
    self.thread.start()

  def _loop(self):
    while self.running:
      try:
        code, data = self.client.GetImageSample()
        if code != 0 or not data:
          self.errors += 1
          time.sleep(0.05)
          continue
        img = Image.open(io.BytesIO(bytes(data))).convert('RGB')
        img = np.asarray(img.resize(self.store_size, Image.BILINEAR))
        with self.lock:
          self.latest = (time.time(), img)
          self.frames += 1
      except Exception:   # keep going; report via self.errors
        self.errors += 1
        time.sleep(0.1)

  def get(self, max_age=1.0):
    with self.lock:
      if self.latest is None or time.time() - self.latest[0] > max_age:
        return None
      return self.latest[1]

  def wait_first(self, timeout=6.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
      if self.get() is not None:
        return True
      time.sleep(0.1)
    return False

  def stop(self):
    self.running = False
