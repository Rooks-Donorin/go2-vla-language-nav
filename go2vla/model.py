"""The VLA action head ("CLIP-Nav-ACT").

    image --CLIP ViT-B/32 (frozen)--> CLS (512) + 49 patch tokens (49x512)
    text  --CLIP text enc (frozen)--> instruction embedding (512)

    1. Grounding map: cosine similarity of every patch with the instruction
       -> a 7x7 "where is the thing I was told to find" heat map.
    2. Tokens: 49 patch tokens (+ their similarity + 2D position),
       FiLM-modulated by the instruction, plus CLS, TEXT, PREV-ACTION and a
       learned [ACT] token.
    3. A 3-layer transformer encoder mixes them.
    4. The [ACT] token is decoded into an action chunk: the next CHUNK=4
       normalized velocity commands (vx, vy, wz), tanh-squashed to [-1, 1].
       (Action chunking as in ACT / pi0; we execute the first action.)

~1.3 M trainable parameters; CLIP's 151 M parameters stay frozen.

Ablation switches (for the report):
    use_text=False     the instruction is replaced by zeros  (no "L")
    use_patches=False  only the CLS vector is used (no spatial grounding)
"""

import torch
import torch.nn as nn

from . import constants as C


class VLAHead(nn.Module):

  def __init__(self, d=192, layers=3, heads=4, dropout=0.1, use_text=True,
               use_patches=True, n_patches=49, emb=512):
    super().__init__()
    self.cfg = dict(d=d, layers=layers, heads=heads, dropout=dropout,
                    use_text=use_text, use_patches=use_patches)
    self.use_text, self.use_patches = use_text, use_patches
    self.patch_in = nn.Linear(emb + 1, d)
    self.pos = nn.Parameter(torch.zeros(1, n_patches, d))
    nn.init.normal_(self.pos, std=0.02)
    self.film = nn.Linear(emb, 2 * d)
    self.cls_in = nn.Linear(emb, d)
    self.text_in = nn.Linear(emb, d)
    self.act_in = nn.Linear(C.ACTION_DIM, d)
    self.act_token = nn.Parameter(torch.zeros(1, 1, d))
    self.type_emb = nn.Parameter(torch.zeros(1, 4, d))
    self.logit_scale = nn.Parameter(torch.tensor(10.0))
    layer = nn.TransformerEncoderLayer(
        d, heads, 4 * d, dropout, batch_first=True, norm_first=True,
        activation='gelu')
    self.encoder = nn.TransformerEncoder(layer, layers)
    self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(),
                             nn.Linear(d, C.CHUNK * C.ACTION_DIM))

  def forward(self, cls, patches, text, prev_action):
    """cls (B,512), patches (B,49,512), text (B,512), prev_action (B,3)
    -> action chunk (B, CHUNK, 3) in [-1, 1], grounding map (B, 49)."""
    cls, patches, text = cls.float(), patches.float(), text.float()
    if not self.use_text:
      text = torch.zeros_like(text)
    sim = torch.einsum('bpe,be->bp', patches, text) * self.logit_scale
    tokens = [self.act_token.expand(len(cls), -1, -1) + self.type_emb[:, :1],
              self.cls_in(cls)[:, None] + self.type_emb[:, 1:2],
              self.text_in(text)[:, None] + self.type_emb[:, 2:3],
              self.act_in(prev_action)[:, None] + self.type_emb[:, 3:4]]
    if self.use_patches:
      p = self.patch_in(torch.cat([patches, sim[..., None]], -1)) + self.pos
      gamma, beta = self.film(text).chunk(2, -1)
      p = p * (1 + gamma[:, None]) + beta[:, None]
      tokens.append(p)
    x = self.encoder(torch.cat(tokens, 1))
    a = torch.tanh(self.out(x[:, 0]))
    return a.view(-1, C.CHUNK, C.ACTION_DIM), sim


def save(model, path, extra=None):
  torch.save(dict(cfg=model.cfg, state=model.state_dict(),
                  extra=extra or {}), path)


def load(path):
  ck = torch.load(path, map_location='cpu', weights_only=False)
  m = VLAHead(**ck['cfg'])
  m.load_state_dict(ck['state'])
  m.eval()
  return m, ck.get('extra', {})
