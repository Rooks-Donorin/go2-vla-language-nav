"""Episode files: one .npz per episode, the same format for sim and real.

  frames_jpeg   uint8 (B,)  all frames as JPEG bytes, concatenated
  frame_offsets int64 (T+1,) frame t = frames_jpeg[off[t]:off[t+1]]
  action        float32 (T, 3)  normalized action label in [-1, 1]
                               (sim: expert; real: measured velocity)
  prev_action   float32 (T, 3)  action executed at the previous step
  instruction   str             the language instruction
  source        str             'sim' or 'real'
  + optional metadata (target, objects, success, ...)

JPEG keeps the dataset small enough to live in the GitHub repo.
"""

import io
import pathlib

import numpy as np
from PIL import Image


def encode_jpeg(img, quality=85):
  buf = io.BytesIO()
  Image.fromarray(img).save(buf, format='JPEG', quality=quality)
  return np.frombuffer(buf.getvalue(), np.uint8)


def decode_jpeg(data):
  return np.asarray(Image.open(io.BytesIO(bytes(data))).convert('RGB'))


def save_episode(path, frames, actions, prev_actions, instruction, source,
                 **meta):
  """frames: list of HxWx3 uint8 arrays OR list of JPEG byte arrays."""
  enc = [f if f.ndim == 1 else encode_jpeg(f) for f in frames]
  off = np.cumsum([0] + [len(e) for e in enc]).astype(np.int64)
  path = pathlib.Path(path)
  path.parent.mkdir(parents=True, exist_ok=True)
  np.savez_compressed(
      path, frames_jpeg=(np.concatenate(enc) if enc else np.zeros(0, np.uint8)),
      frame_offsets=off,
      action=np.asarray(actions, np.float32),
      prev_action=np.asarray(prev_actions, np.float32),
      instruction=np.array(instruction), source=np.array(source),
      **{k: np.asarray(v) for k, v in meta.items()})


class Episode:

  def __init__(self, path):
    self.path = pathlib.Path(path)
    with np.load(path, allow_pickle=False) as z:
      self.d = {k: z[k] for k in z.files}
    self.instruction = str(self.d['instruction'])
    self.source = str(self.d['source'])
    self.action = self.d['action']
    self.prev_action = self.d['prev_action']

  def __len__(self):
    return len(self.action)

  def frame_bytes(self, t):
    off = self.d['frame_offsets']
    return self.d['frames_jpeg'][off[t]:off[t + 1]]

  def frame(self, t):
    return decode_jpeg(self.frame_bytes(t))

  def frames(self):
    return [self.frame(t) for t in range(len(self))]


def list_episodes(folder):
  return sorted(f for f in pathlib.Path(folder).rglob('*.npz')
                if f.name.startswith('ep'))
