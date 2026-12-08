"""The pretrained vision-language backbone: OpenCLIP ViT-B/32 (LAION-400M).

We keep CLIP frozen and read two things from it:

  * image features: the CLS embedding (512) AND the 7x7 = 49 patch tokens,
    each projected into CLIP's joint image-text space (49 x 512). Patch
    tokens keep *where* things are in the image, which a navigation policy
    needs ("the red ball is on the left -> turn left").
  * text features: the CLIP sentence embedding of the instruction (512).

Because CLIP is frozen, features are computed once and cached, so the
action head trains in minutes on a CPU.

The weights (~600 MB) are downloaded once from the official OpenCLIP
GitHub release into ~/.cache/go2vla/ (override with --clip-weights or the
GO2VLA_CLIP_WEIGHTS environment variable).
"""

import os
import pathlib
import urllib.request

import open_clip  # noqa: F401  (import before mujoco: avoids an OSMesa crash)
import numpy as np
import torch
from PIL import Image

from . import constants as C

ARCH = 'ViT-B-32-quickgelu'
WEIGHTS_URL = ('https://github.com/mlfoundations/open_clip/releases/download/'
               'v0.2-weights/vit_b_32-quickgelu-laion400m_e32-46683a32.pt')
MEAN = np.array([0.48145466, 0.4578275, 0.40821073], np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], np.float32)


def weights_path(path=None):
  path = path or os.environ.get('GO2VLA_CLIP_WEIGHTS')
  if path:
    return pathlib.Path(path)
  p = pathlib.Path.home() / '.cache' / 'go2vla' / WEIGHTS_URL.split('/')[-1]
  if not p.exists():
    p.parent.mkdir(parents=True, exist_ok=True)
    print(f'Downloading OpenCLIP weights (~600 MB) to {p} ...')
    tmp = p.with_suffix(f'.{os.getpid()}.part')
    urllib.request.urlretrieve(WEIGHTS_URL, tmp)
    tmp.rename(p)
  return p


class ClipBackbone:

  def __init__(self, weights=None, device='cpu'):
    self.device = device
    self.model, _, _ = open_clip.create_model_and_transforms(
        ARCH, pretrained=str(weights_path(weights)))
    self.model.eval().to(device)
    self.model.visual.output_tokens = True
    self.tokenizer = open_clip.get_tokenizer(ARCH)
    torch.set_grad_enabled(False)

  @staticmethod
  def preprocess(img):
    """HxWx3 uint8 (any aspect) -> 3x224x224 float. We *squash* rather than
    crop so the full wide field of view is kept (sim and real alike)."""
    im = Image.fromarray(img).resize((C.MODEL_IMG, C.MODEL_IMG),
                                     Image.BICUBIC)
    x = (np.asarray(im, np.float32) / 255.0 - MEAN) / STD
    return x.transpose(2, 0, 1)

  def encode_images(self, images, batch=64):
    """List of uint8 images -> (cls (N,512), patches (N,49,512)), both
    L2-normalized, float16 numpy."""
    cls_out, patch_out = [], []
    vis = self.model.visual
    for i in range(0, len(images), batch):
      x = torch.from_numpy(np.stack(
          [self.preprocess(im) for im in images[i:i + batch]])).to(self.device)
      pooled, tokens = vis(x)
      tokens = tokens @ vis.proj
      pooled = torch.nn.functional.normalize(pooled, dim=-1)
      tokens = torch.nn.functional.normalize(tokens, dim=-1)
      cls_out.append(pooled.cpu().numpy().astype(np.float16))
      patch_out.append(tokens.cpu().numpy().astype(np.float16))
    return np.concatenate(cls_out), np.concatenate(patch_out)

  def encode_texts(self, texts):
    tok = self.tokenizer(list(texts)).to(self.device)
    t = self.model.encode_text(tok)
    t = torch.nn.functional.normalize(t, dim=-1)
    return t.cpu().numpy().astype(np.float32)
