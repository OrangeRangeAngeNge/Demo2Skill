"""Input: interaction evidence or grasp handle. Output: hand proposals, pinch evidence or bounded finger control."""
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import mujoco
from ego2skill.tools.geometry import Scene, CollisionContact, FINGERS

from ego2skill.tools import camera
from ego2skill.tools.hand import fit, evaluate, test
from ego2skill.tools.contracts import candidate
from ego2skill.tools.io import write


def node_hand(context, side, event, observation, nodes_world, output):
    """Input: agent-selected interaction frame and world nodes. Output: evidence + unqualified hand seed."""
    out = Path(output); out.mkdir(parents=True, exist_ok=False)
    frozen = camera.selection(context, event, observation)
    write(out/'observation.json', frozen)
    evidence = camera.review(context, event, frozen, nodes_world, out/'nodes')
    hand = candidate(context, event, fit(context, side, nodes_world, out/'fit.json'))
    views = evaluate(context, side, hand, out/'hand')
    return dict(hand=hand, evidence=evidence, views=views, physical_success=False)


def pinch_test(context, side, event, hand, output):
    """Input: authored opposing-contact hand/approach. Output: closure/hold evidence, not whole-task success.

    The agent uses geometry/FK/IK to propose opposing thumb/finger contacts first.
    This skill never adds a lift, attaches objects, or changes the scene.
    """
    if event['contact_mode'] != 'hold':
        raise ValueError('Pinch initialization is only a hold proposal')
    return test(context, side, event, hand, output)


def opposing_contacts(context, side, event, hand, pad_bodies, output):
    """Input: proposed hand + two named opposing finger bodies. Output: actual two-sided force coverage."""
    import mujoco
    import numpy as np
    from ego2skill.tools.io import scene
    from ego2skill.tools.budget import charge
    if len(pad_bodies) != 2 or pad_bodies[0] == pad_bodies[1]:
        raise ValueError('Specify two distinct opposing finger bodies')
    s = scene(context); owned = set(s.hand(side)['bodies'])
    groups = [set(s.descendants(s.m.body(name).id)) for name in pad_bodies]
    if any(not g <= owned for g in groups) or groups[0] & groups[1]:
        raise ValueError('Opposing bodies must be disjoint parts of this hand')
    report = pinch_test(context, side, event, hand, output)
    target = set(s.descendants(s.m.body(event['object']).id)); passed = []
    with np.load(Path(output)/'trajectory.npz') as data:
        for i in np.flatnonzero((data.get('program_time', data['source_time']) >= event['grasp']) & (data.get('program_time', data['source_time']) < event['release'])):
            charge(context)
            mujoco.mj_setState(s.m, s.d, data['state'][i], int(data['state_spec'])); mujoco.mj_forward(s.m, s.d)
            force = np.zeros((2, 3))
            for j, contact in enumerate(s.d.contact):
                a, b = int(s.m.geom_bodyid[contact.geom1]), int(s.m.geom_bodyid[contact.geom2])
                f = np.zeros(6); mujoco.mj_contactForce(s.m, s.d, j, f)
                for k, group in enumerate(groups):
                    if a in group and b in target:
                        force[k] -= max(0, f[0])*contact.frame[:3]
                    elif b in group and a in target:
                        force[k] += max(0, f[0])*contact.frame[:3]
            norms = np.linalg.norm(force, axis=1)
            passed.append(bool(np.all(norms > .01) and np.dot(force[0], force[1])/(norms[0]*norms[1]) < -.3))
    report['opposing_contact_fraction'] = float(np.mean(passed)) if passed else 0.
    report['passed'] = bool(report['passed'] and report['opposing_contact_fraction'] >= .8)
    report['qualification'] = 'local opposing-contact initialization only'
    write(Path(output)/'pinch_result.json', report)
    return report




# Input: model/handle and current contact state. Output: bounded acquire/hold/release finger targets.
def _scene(model_or_scene):
    if hasattr(model_or_scene, 'm') and hasattr(model_or_scene, 'hand'):
        return model_or_scene
    # Scene.hand only uses model topology and its mapping cache, no simulation.
    view = Scene.__new__(Scene); view.m = model_or_scene; view._hands = {}
    return view



def validate_handle(model_or_scene, handle):
    """Validate a reusable grasp independently of destinations/whole episodes."""
    scene = _scene(model_or_scene)
    value = json.loads(json.dumps(handle, allow_nan=False))
    if not isinstance(value, dict) or not isinstance(value.get('id'), str) or not value['id']:
        raise ValueError('GraspHandle requires a nonempty id')
    side = value.get('side')
    if side not in ('right', 'left'):
        raise ValueError('GraspHandle side must be right or left')
    hand = scene.hand(side)
    if value.get('joint_names') != hand['names']:
        raise ValueError('GraspHandle joint_names must match actual actuator ordering')
    obj = value.get('object')
    if not isinstance(obj, str) or mujoco.mj_name2id(scene.m, mujoco.mjtObj.mjOBJ_BODY, obj) < 1:
        raise ValueError('GraspHandle requires an existing object body')
    if int(scene.m.body(obj).id) in hand['bodies']:
        raise ValueError('A hand cannot be its own grasped object')
    for key in ('open', 'closed'):
        q = np.asarray(value.get(key), float)
        if q.shape != (len(hand['names']),) or not np.isfinite(q).all():
            raise ValueError(f'Invalid {key} joint target vector')
        if np.any(q < hand['bounds'][:, 0] - 1e-9) or np.any(q > hand['bounds'][:, 1] + 1e-9):
            raise ValueError(f'{key} joints outside model limits')
    fingers = value.get('required_fingers')
    if not isinstance(fingers, list) or not fingers or len(set(fingers)) != len(fingers) or any(f not in FINGERS for f in fingers):
        raise ValueError('GraspHandle requires unique explicit required_fingers')
    auxiliary = value.setdefault('auxiliary_fingers', [])
    if not isinstance(auxiliary, list) or any(f not in FINGERS for f in auxiliary) or len(set(auxiliary)) != len(auxiliary) or set(auxiliary) & set(fingers):
        raise ValueError('auxiliary_fingers must be unique valid fingers disjoint from required_fingers')
    participating = fingers + auxiliary
    mapping = CollisionContact(scene.m).mapping(side)
    if any(not mapping[f]['supported'] for f in participating):
        raise ValueError('Required finger has no model-derived fingertip collision mapping')
    policy = value.setdefault('hold_policy', {'type': 'joint_hold'})
    if not isinstance(policy, dict) or policy.get('type') not in ('joint_hold', 'normal_force'):
        raise ValueError('Unsupported hold policy')
    if policy['type'] == 'normal_force':
        targets = policy.get('targets_N')
        if not isinstance(targets, dict) or not targets or set(targets) - set(participating):
            raise ValueError('Normal-force targets must name declared required_fingers or auxiliary_fingers')
        if any(not np.isfinite(v) or not .01 <= v <= 100 for v in targets.values()):
            raise ValueError('Normal-force targets must be between 0.01 and 100 N')
        limits = {'kp': (.0002, 1e-8, .02), 'speed_limit': (.005, 1e-6, .05),
                  'joint_speed_limit': (.5, 1e-4, 5.), 'offset_limit': (.2, 1e-5, .8),
                  'filter_tau': (.02, 1e-4, 1.), 'damping': (.0001, 1e-8, .01)}
        for key, (default, lower, upper) in limits.items():
            p = float(policy.setdefault(key, default))
            if not np.isfinite(p) or not lower <= p <= upper:
                raise ValueError(f'Invalid bounded hold policy parameter {key}')
            policy[key] = p
    value.setdefault('version', 1)
    # Qualification cannot be asserted by a handle author: measured runner
    # evidence is required whenever a held relation is established.
    value['contact_mapping'] = {f: mapping[f] for f in participating}
    return value



def finger_targets(handle, phase, progress):
    """Minimum-jerk interpolation for local acquisition/release finger phases."""
    if phase not in ('acquire', 'release', 'hold'):
        raise ValueError(f'Unknown finger phase {phase}')
    u = float(progress)
    if not np.isfinite(u):
        raise ValueError('Nonfinite skill progress')
    u = np.clip(u, 0., 1.); w = u*u*u*(10 + u*(-15 + 6*u))
    opened, closed = np.asarray(handle['open'], float), np.asarray(handle['closed'], float)
    if phase == 'hold':
        return closed.copy()
    if phase == 'release':
        opened, closed = closed, opened
    return opened + w * (closed - opened)



class GripController:
    """Joint hold or bounded normal-force servo using actual distal contacts.

    Contact-frame normal direction is converted to world coordinates before a
    Jacobian maps desired pad displacement to finger joint offsets. When a
    contact vanishes, nearest proxy/object distance supplies the approach axis;
    this does not claim that a grasp has been acquired. The evaluator decides.
    """
    def __init__(self, scene_or_model, side, handle):
        self.scene = _scene(scene_or_model); self.m = self.scene.m
        self.handle = validate_handle(self.scene, handle)
        if side != self.handle['side']:
            raise ValueError('Controller side disagrees with grasp handle')
        self.side = side; self.hand = self.scene.hand(side); self.policy = self.handle['hold_policy']
        self.geometry = CollisionContact(self.m); self.mapping = self.geometry.mapping(side)
        self.object_geoms = self.geometry.object_geoms(self.handle['object'])
        self.offset = np.zeros(len(self.hand['names']))
        self.filtered = {f: 0. for f in self.policy.get('targets_N', {})}
        self.last_target = None; self.elapsed = 0.; self.saturation_steps = 0; self.steps = 0
        self.telemetry = {}
        self.signature = hashlib.sha256(json.dumps(self.handle, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
        self.finger_columns = {f: np.array([i for i, n in enumerate(self.hand['names']) if f in n], dtype=int)
                               for f in FINGERS}

    def _normal_observation(self, d, finger):
        proxies = set(self.mapping[finger]['collision_geom_ids']); objects = set(self.object_geoms)
        force, axes = 0., []
        for ci, c in enumerate(d.contact):
            a, b = int(c.geom1), int(c.geom2)
            if not ((a in proxies and b in objects) or (b in proxies and a in objects)):
                continue
            f = np.zeros(6); mujoco.mj_contactForce(self.m, d, ci, f)
            normal = max(0., float(f[0])); force += normal
            pg = a if a in proxies else b
            axes.append((max(normal, .001), c.pos.copy(), c.frame[:3].copy() * (1 if a in proxies else -1), int(self.m.geom_bodyid[pg])))
        if not axes:
            nearest = None
            for pg in proxies:
                for og in objects:
                    points = np.zeros(6)
                    dist = mujoco.mj_geomDistance(self.m, d, pg, og, 10., points)
                    if nearest is None or dist < nearest[0]:
                        direction = points[3:] - points[:3]
                        length = np.linalg.norm(direction)
                        if length > 1e-10:
                            nearest = (dist, points[:3], direction/length, int(self.m.geom_bodyid[pg]))
            if nearest is not None:
                _, point, normal, body = nearest; axes = [(1., point, normal, body)]
        return force, axes

    def step(self, d, base_joint_targets, dt):
        q = np.asarray(base_joint_targets, float)
        dt = float(dt)
        if q.shape != self.offset.shape or not np.isfinite(q).all() or not np.isfinite(dt) or dt <= 0:
            raise ValueError('Invalid grip action or timestep')
        if np.any(q < self.hand['bounds'][:, 0]-1e-8) or np.any(q > self.hand['bounds'][:, 1]+1e-8):
            raise ValueError('Base finger targets outside model limits')
        saturation = False; observations = {};previous_offset=self.offset.copy()
        if self.policy['type'] == 'normal_force':
            alpha = -np.expm1(-dt/self.policy['filter_tau'])
            offset_rate = np.zeros_like(self.offset)
            for finger, target in self.policy['targets_N'].items():
                force, axes = self._normal_observation(d, finger)
                self.filtered[finger] += alpha * (force - self.filtered[finger])
                velocity = float(np.clip(self.policy['kp'] * (target-self.filtered[finger]),
                                         -self.policy['speed_limit'], self.policy['speed_limit']))
                cols = self.finger_columns[finger]
                row = np.zeros(len(cols)); weight = sum(a[0] for a in axes)
                for w, point, normal, body in axes:
                    jp = np.zeros((3, self.m.nv)); jr = np.zeros_like(jp)
                    mujoco.mj_jac(self.m, d, jp, jr, point, body)
                    row += (w/max(weight, 1e-15)) * (normal @ jp[:, self.hand['dofs'][cols]])
                joint_rate = row * velocity / (row @ row + self.policy['damping']**2)
                limited = np.clip(joint_rate, -self.policy['joint_speed_limit'], self.policy['joint_speed_limit'])
                saturation |= bool(np.any(np.abs(joint_rate-limited) > 1e-12))
                offset_rate[cols] += limited
                observations[finger] = dict(force_N=force, filtered_force_N=float(self.filtered[finger]),
                                            target_N=float(target), contact=force >= .05, axis_available=bool(axes))
            desired = self.offset + offset_rate * dt
            clipped = np.clip(desired, -self.policy['offset_limit'], self.policy['offset_limit'])
            saturation |= bool(np.any(np.abs(desired-clipped) > 1e-12))
            self.offset = clipped
        # The rate limit belongs to force-feedback corrections, not the moving
        # acquisition baseline. Global command speed is checked by the executor.
        if self.policy['type'] == 'normal_force':
            delta=self.policy['joint_speed_limit']*dt
            limited=np.clip(self.offset,previous_offset-delta,previous_offset+delta)
            saturation |= bool(np.any(np.abs(self.offset-limited)>1e-12))
            self.offset=limited
        requested = q + self.offset
        result = np.clip(requested, *self.hand['bounds'].T)
        saturation |= bool(np.any(np.abs(result-requested) > 1e-12))
        # Absolute joint limits take priority when a moving base consumes the
        # correction's available range; anti-windup follows the clipped output.
        # Anti-windup: do not retain an offset that the bounded output rejected.
        self.offset = result-q
        self.last_target = result.copy(); self.elapsed += dt; self.steps += 1
        self.saturation_steps += int(saturation)
        self.telemetry = dict(saturated=saturation, fingers=observations,
                              contact_lost=[f for f, v in observations.items() if not v['contact']],
                              max_offset_rad=float(np.max(np.abs(self.offset))))
        return result.copy()

    def export_state(self):
        return dict(version=1, signature=self.signature, offset=self.offset.tolist(), filtered=copy.deepcopy(self.filtered),
                    last_target=None if self.last_target is None else self.last_target.tolist(), elapsed=self.elapsed,
                    steps=self.steps, saturation_steps=self.saturation_steps, telemetry=copy.deepcopy(self.telemetry))

    def restore_state(self, state):
        if state.get('version') != 1 or state.get('signature') != self.signature:
            raise ValueError('Grip checkpoint version/handle mismatch')
        offset = np.asarray(state['offset'], float)
        last = None if state['last_target'] is None else np.asarray(state['last_target'], float)
        if offset.shape != self.offset.shape or not np.isfinite(offset).all() or (last is not None and (last.shape != offset.shape or not np.isfinite(last).all())):
            raise ValueError('Malformed grip checkpoint')
        limit = self.policy.get('offset_limit', 0.)
        if np.any(np.abs(offset) > limit+1e-8) or (last is not None and (np.any(last < self.hand['bounds'][:, 0]-1e-8) or np.any(last > self.hand['bounds'][:, 1]+1e-8))):
            raise ValueError('Grip checkpoint exceeds action bounds')
        filtered = state['filtered']
        if set(filtered) != set(self.filtered) or not all(np.isfinite(v) and v >= 0 for v in filtered.values()):
            raise ValueError('Malformed force filter checkpoint')
        self.offset = offset.copy(); self.last_target = None if last is None else last.copy()
        self.filtered = {k: float(v) for k, v in filtered.items()}
        self.elapsed = float(state['elapsed']); self.steps = int(state['steps']); self.saturation_steps = int(state['saturation_steps'])
        if not np.isfinite(self.elapsed) or self.elapsed < 0 or not 0 <= self.saturation_steps <= self.steps:
            raise ValueError('Malformed grip checkpoint counters')
        self.telemetry = copy.deepcopy(state.get('telemetry', {}))

