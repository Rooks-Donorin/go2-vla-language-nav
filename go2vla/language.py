"""Natural-language instructions for the "go to the <object>" task.

An instruction names the target by color and shape ("the red ball"), or by
color alone / shape alone when that is enough to pick one object out of the
scene ("the green one", "the box"). Some sentence templates are held out of
training so we can test generalization to new phrasings.
"""

TRAIN_TEMPLATES = [
    'go to the {ref}',
    'walk to the {ref}',
    'find the {ref}',
    'move toward the {ref}',
    'head over to the {ref}',
    'navigate to the {ref}',
]
HELDOUT_TEMPLATES = [
    'can you approach the {ref}',
    'please trot over to the {ref} and stop',
]

SHAPE_WORDS = {'ball': 'ball', 'box': 'box', 'cylinder': 'cylinder'}


def reference(target, scene_objects, rng):
  """How to refer to `target` among `scene_objects` (list of (color, shape)).

  Full "color shape" most of the time; color-only or shape-only when that is
  unambiguous in this scene (so the model must actually look at the scene).
  """
  color, shape = target
  options = [f'{color} {SHAPE_WORDS[shape]}']
  if sum(c == color for c, _ in scene_objects) == 1:
    options.append(f'{color} one')
  if sum(s == shape for _, s in scene_objects) == 1:
    options.append(SHAPE_WORDS[shape])
  weights = [0.7] + [0.3 / (len(options) - 1)] * (len(options) - 1) if len(
      options) > 1 else [1.0]
  return options[rng.choice(len(options), p=weights)]


def make_instruction(target, scene_objects, rng, heldout_template=False):
  templates = HELDOUT_TEMPLATES if heldout_template else TRAIN_TEMPLATES
  t = templates[rng.integers(len(templates))]
  return t.format(ref=reference(target, scene_objects, rng))
