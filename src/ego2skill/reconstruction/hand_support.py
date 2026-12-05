"""Input: observed initial hand supports. Output: reconstruction-only pose preservation."""
import mujoco
import numpy as np

POLICY = '''Identify objects already supported by hands at the FIRST source frame.
Declare metadata(initial_hand_support=[{object:root_body_name, hands:[left/right],
evidence:source_frames_and_observed_support}]) using blender_modeling.
Keep these free objects at their observed world poses, even when suspended above
the table. Do not ground their boxes, invent a pedestal, remove gravity or weld
them. Preserve articulated child joints and initial coordinates. Reconstruction
probes preserve this assembly's pose only; real grasp support is deferred to the
trajectory agent. Occluded support must be reported as uncertain, not invented.
'''


def supports(scene):
    """Validate evidence and hand bindings; one record per free root assembly."""
    rows = scene.get('initial_hand_support', [])
    if not isinstance(rows, list):
        raise ValueError('initial_hand_support must be a list')
    bodies = {b['name']: b for b in scene['bodies']}; seen = set()
    for row in rows:
        body = bodies.get(row.get('object')); hands = row.get('hands')
        if body is None or body.get('parent') is not None or body['motion'] != 'free':
            raise ValueError('Hand-supported object must be a free root body')
        if body['name'] in seen or not isinstance(hands, list) or not hands or any(h not in ('left', 'right') for h in hands) or len(set(hands)) != len(hands):
            raise ValueError('Initial hand support needs unique object and left/right hands')
        if not isinstance(row.get('evidence'), str) or not row['evidence'].strip():
            raise ValueError('Initial hand support needs source evidence')
        seen.add(body['name'])
    return rows


def held_bodies(scene):
    names = {r['object'] for r in supports(scene)}
    # General-scene bodies are parent-first, including articulated tool components.
    for body in scene['bodies']:
        if body.get('parent') in names:
            names.add(body['name'])
    return names


class PassiveStep:
    """Pin declared assemblies only during reconstruction; never modify the model/export."""
    def __init__(self, model, data, scene):
        self.names = held_bodies(scene)
        qpos, dofs = [], []
        for j in range(model.njnt):
            if model.body(int(model.jnt_bodyid[j])).name not in self.names:
                continue
            kind = int(model.jnt_type[j]); nq, nv = {0: (7, 6), 1: (4, 3)}.get(kind, (1, 1))
            qpos.extend(range(int(model.jnt_qposadr[j]), int(model.jnt_qposadr[j])+nq))
            dofs.extend(range(int(model.jnt_dofadr[j]), int(model.jnt_dofadr[j])+nv))
        self.qpos = np.asarray(qpos, dtype=int); self.dofs = np.asarray(dofs, dtype=int)
        self.initial = data.qpos[self.qpos].copy()

    def __call__(self, model, data):
        mujoco.mj_step(model, data)
        if self.names:
            data.qpos[self.qpos] = self.initial
            data.qvel[self.dofs] = 0
            data.qacc_warmstart[self.dofs] = 0
            mujoco.mj_forward(model, data)
