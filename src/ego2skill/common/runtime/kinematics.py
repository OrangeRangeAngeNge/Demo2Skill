"""Shared geometric tools on disposable state; never an execution controller.

FK/Jacobians/distances reuse Scene and MuJoCo. IK uses bounded least-squares
with analytic point Jacobians and explicit task-space constraints.
Units: world metres, radians, wxyz quaternions. No function calls mj_step.
"""
import time

import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from ego2skill.tools.geometry import Scene


OPERATIONS = ('fk', 'jacobian', 'ik', 'distance')


def _fields(value, allowed, label):
    if not isinstance(value, dict) or set(value) - set(allowed):
        raise ValueError(f'Unknown fields or invalid object in {label}; allowed: {sorted(allowed)}')


def _vector(value, n, label):
    a = np.asarray(value, dtype=float)
    if a.shape != (n,) or not np.isfinite(a).all():
        raise ValueError(f'{label} must contain {n} finite numbers')
    return a


def _number(value, low, high, label):
    a = float(value)
    if not np.isfinite(a) or not low <= a <= high:
        raise ValueError(f'{label} must be in [{low}, {high}]')
    return a


def _rotation(value):
    q = _vector(value, 4, 'quaternion')
    if np.linalg.norm(q) < 1e-12:
        raise ValueError('Quaternion cannot be zero')
    return Rotation.from_quat(q[[1, 2, 3, 0]])


def _quat(rotation):
    return rotation.as_quat()[[3, 0, 1, 2]]


def _ident(model, kind, name):
    if not isinstance(name, str):
        raise ValueError(f'{kind} must be an exact model name')
    ident = mujoco.mj_name2id(model, getattr(mujoco.mjtObj, 'mjOBJ_' + kind.upper()), name)
    if ident < 0:
        raise ValueError(f'Unknown {kind}: {name}')
    return ident


def _point(scene, spec):
    keys = [k for k in ('body', 'site', 'geom') if k in spec]
    if len(keys) != 1:
        raise ValueError('Each point needs exactly one of body, site, geom')
    kind = keys[0]
    ident = _ident(scene.m, kind, spec[kind])
    local = _vector(spec.get('local_pos', [0, 0, 0]), 3, 'local_pos')
    body = ident if kind == 'body' else int(getattr(scene.m, kind + '_bodyid')[ident])
    return dict(kind=kind, ident=ident, body=body, name=spec[kind], local=local)


def _transform(scene, point):
    d, k, i = scene.d, point['kind'], point['ident']
    pos = (d.xpos if k == 'body' else getattr(d, k + '_xpos'))[i]
    mat = (d.xmat if k == 'body' else getattr(d, k + '_xmat'))[i].reshape(3, 3)
    return pos + mat @ point['local'], Rotation.from_matrix(mat)


def _point_jacobian(scene, point, side):
    pos, _ = _transform(scene, point)
    return scene.body_jacobian(point['body'], point=pos, side=side)


def _pose(scene, side):
    h = scene.hand(side)
    root = scene.d.qpos[h['root_qa']:h['root_qa'] + 7]
    return dict(wrist_pos=root[:3].tolist(), wrist_quat=root[3:].tolist(),
                joints=scene.d.qpos[h['qa']].tolist(), joint_names=h['names'])


def _set_pose(scene, side, supplied):
    h, pose = scene.hand(side), _pose(scene, side)
    _fields(supplied, pose, 'pose')
    pose.update(supplied)
    if pose['joint_names'] != h['names']:
        raise ValueError('joint_names must match actuator order')
    q = _vector(pose['joints'], len(h['names']), 'joints')
    if np.any(q < h['bounds'][:, 0]) or np.any(q > h['bounds'][:, 1]):
        raise ValueError('Pose joints outside model/actuator limits')
    scene.pose(side, pose['wrist_pos'], pose['wrist_quat'], q)


def _pairs(scene, specs):
    if not isinstance(specs, list) or len(specs) > 256:
        raise ValueError('clearance_pairs must be a list of at most 256 pairs')
    pairs = []
    for p in specs:
        _fields(p, ('geom1', 'geom2', 'minimum_distance_m'), 'clearance pair')
        a, b = (_ident(scene.m, 'geom', p[k]) for k in ('geom1', 'geom2'))
        if a == b:
            raise ValueError('A clearance pair needs distinct geometries')
        minimum = _number(p.get('minimum_distance_m', 0), -.01, .1, 'minimum_distance_m')
        pairs.append((a, b, minimum))
    return pairs


def _distances(scene, pairs):
    return [dict(geom1=scene.m.geom(a).name, geom2=scene.m.geom(b).name,
                 minimum_distance_m=minimum, **scene.distance(a, b)) for a, b, minimum in pairs]


def _ik(scene, side, spec):
    h, initial = scene.hand(side), _pose(scene, side)
    seed = np.asarray(initial['joints'])
    names = spec.get('solve_joints', h['names'])
    if not isinstance(names, list) or len(set(names)) != len(names) or set(names) - set(h['names']):
        raise ValueError('solve_joints must be unique actuated joint names for this hand')
    selected = np.array([h['names'].index(n) for n in names], dtype=int)
    move_wrist = spec.get('solve_wrist', False)
    if not isinstance(move_wrist, bool):
        raise ValueError('solve_wrist must be boolean')
    if not len(selected) and not move_wrist:
        raise ValueError('IK needs at least one variable')
    limits = h['bounds'].copy()
    for name, bounds in spec.get('joint_ranges', {}).items():
        if name not in h['names']:
            raise ValueError('Unknown joint in joint_ranges: ' + name)
        i = h['names'].index(name)
        lo, hi = _vector(bounds, 2, 'joint range')
        if lo >= hi or lo < limits[i, 0] or hi > limits[i, 1]:
            raise ValueError('joint_ranges must narrow model limits with lower < upper')
        limits[i] = [lo, hi]
    fixed = np.array([i for i in range(len(seed)) if i not in selected], dtype=int)
    if np.any(seed[fixed] < limits[fixed, 0]) or np.any(seed[fixed] > limits[fixed, 1]):
        raise ValueError('Locked joints violate requested joint_ranges')
    targets = spec.get('targets')
    if not isinstance(targets, list) or not 1 <= len(targets) <= 64:
        raise ValueError('IK needs 1 to 64 targets')
    prepared = []
    for t in targets:
        _fields(t, ('body', 'site', 'geom', 'local_pos', 'position', 'quaternion',
                    'position_tolerance_m', 'orientation_tolerance_rad'), 'IK target')
        point = _point(scene, t)
        if point['body'] not in h['bodies']:
            raise ValueError('IK targets must belong to the selected hand; use held-object transforms for tools')
        position = _vector(t['position'], 3, 'target position') if 'position' in t else None
        orientation = _rotation(t['quaternion']) if 'quaternion' in t else None
        if position is None and orientation is None:
            raise ValueError('IK target requires position and/or quaternion')
        ptol = _number(t.get('position_tolerance_m', .001), 1e-6, .1, 'position_tolerance_m')
        rtol = _number(t.get('orientation_tolerance_rad', .05), 1e-5, np.pi, 'orientation_tolerance_rad')
        prepared.append((point, position, orientation, ptol, rtol))
    pairs = _pairs(scene, spec.get('clearance_pairs', []))
    prior = _vector(spec.get('reference_joints', seed), len(seed), 'reference_joints')
    if np.any(prior < h['bounds'][:, 0]) or np.any(prior > h['bounds'][:, 1]):
        raise ValueError('reference_joints outside model limits')
    regularization = _number(spec.get('joint_regularization', .025), 0., 100., 'joint_regularization')
    # Uncertain whole-hand shape is represented by soft intervals and joint
    # relationships, not by fixing unseen fingers straight or requiring load.
    postures, couplings = [], []
    for field in ('posture_targets', 'joint_couplings'):
        if not isinstance(spec.get(field, []), list) or len(spec.get(field, [])) > 128:
            raise ValueError(field + ' must be a list of at most 128 terms')
    def joint_index(name):
        if name not in h['names']:
            raise ValueError('Unknown posture joint: ' + str(name))
        return h['names'].index(name)
    for term in spec.get('posture_targets', []):
        _fields(term, ('joint', 'range_rad', 'weight'), 'posture target')
        i = joint_index(term.get('joint'))
        a, b = _vector(term.get('range_rad'), 2, 'posture range_rad')
        if a > b or a < h['bounds'][i, 0] or b > h['bounds'][i, 1]:
            raise ValueError('Posture interval must lie inside model limits')
        postures.append((i, a, b, _number(term.get('weight', 1.), 0., 100., 'posture weight')))
    for term in spec.get('joint_couplings', []):
        _fields(term, ('joint', 'reference_joint', 'ratio', 'offset_rad', 'weight'), 'joint coupling')
        i, j = joint_index(term.get('joint')), joint_index(term.get('reference_joint'))
        if i == j:
            raise ValueError('Coupling needs two different joints')
        couplings.append((i, j, _number(term.get('ratio', 1.), -10., 10., 'coupling ratio'),
            _number(term.get('offset_rad', 0.), -np.pi, np.pi, 'coupling offset'),
            _number(term.get('weight', 1.), 0., 100., 'coupling weight')))
    nfev = _number(spec.get('max_nfev', 100), 1, 400, 'max_nfev')
    if nfev != int(nfev):
        raise ValueError('max_nfev must be an integer')
    duration = _number(spec.get('time_limit_s', 20), .01, 60, 'time_limit_s')
    origin, rotation = np.asarray(initial['wrist_pos']), _rotation(initial['wrist_quat'])
    low, high = limits[selected].T
    x0 = np.clip(seed[selected], low, high)
    if move_wrist:
        extent = _number(spec.get('wrist_translation_bound_m', .08), 1e-6, .5, 'wrist_translation_bound_m')
        angle = _number(spec.get('wrist_rotation_bound_rad', .6), 1e-6, np.pi, 'wrist_rotation_bound_rad')
        low, high = np.r_[[-extent]*3, [-angle]*3, low], np.r_[[extent]*3, [angle]*3, high]
        x0 = np.r_[np.zeros(6), x0]
    started = time.monotonic()
    best = [np.inf, x0.copy()]
    evaluations = 0

    def apply(x):
        q = seed.copy()
        q[selected] = x[6:] if move_wrist else x
        pos = origin + x[:3] if move_wrist else origin
        rot = Rotation.from_rotvec(x[3:6]) * rotation if move_wrist else rotation
        scene.pose(side, pos, _quat(rot), q)
        return q

    def residual(x):
        nonlocal evaluations
        if time.monotonic() - started > duration:
            raise TimeoutError('IK time budget exhausted')
        evaluations += 1
        q = apply(x)
        rows = []
        for point, pos, rot, ptol, rtol in prepared:
            actual_pos, actual_rot = _transform(scene, point)
            if pos is not None:
                rows.extend((actual_pos - pos) / ptol)
            if rot is not None:
                rows.extend((rot.inv() * actual_rot).as_rotvec() / rtol)
        for a, b, minimum in pairs:
            rows.append(min(0., scene.distance(a, b)['distance'] - minimum) / .001)
        rows.extend((q[selected] - prior[selected]) * regularization)
        rows.extend((q[i]-np.clip(q[i], a, b))*weight for i, a, b, weight in postures)
        rows.extend((q[i]-ratio*q[j]-offset)*weight for i, j, ratio, offset, weight in couplings)
        if move_wrist:
            rows.extend(x[:3] * .1)
            rows.extend(x[3:6] * .35)
        rows = np.asarray(rows)
        cost = float(rows @ rows)
        if cost < best[0]:
            best[:] = [cost, x.copy()]
        return rows

    def jacobian(x):
        # Existing sparse_ik method: exact MuJoCo point Jacobian for fixed-wrist
        # position targets. Orientation/free-root/distance cases use finite differences.
        apply(x)
        rows = [_point_jacobian(scene, p, side)[0][:, 6 + selected] / ptol
                for p, pos, rot, ptol, rtol in prepared]
        return np.vstack([*rows, regularization * np.eye(len(selected))])

    analytic = not move_wrist and not pairs and not postures and not couplings and all(rot is None for _, _, rot, _, _ in prepared)
    timed_out = False
    try:
        result = least_squares(residual, x0, bounds=(low, high),
                               jac=jacobian if analytic else '2-point', max_nfev=int(nfev))
        termination, optimizer_success = result.message, bool(result.success)
    except TimeoutError as exc:
        timed_out = True
        termination, optimizer_success = str(exc), False
    apply(best[1])
    errors, failures = [], []
    for index, (point, pos, rot, ptol, rtol) in enumerate(prepared):
        actual_pos, actual_rot = _transform(scene, point)
        pe = float(np.linalg.norm(actual_pos - pos)) if pos is not None else None
        re = float((rot.inv() * actual_rot).magnitude()) if rot is not None else None
        passed = (pe is None or pe <= ptol) and (re is None or re <= rtol)
        errors.append(dict(target=index, name=point['name'], position_error_m=pe,
                           orientation_error_rad=re, passed=passed))
        if not passed:
            failures.append(f'target_{index}_tolerance')
    distances = _distances(scene, pairs)
    for index, pair in enumerate(distances):
        if pair['distance'] < pair['minimum_distance_m'] - 1e-7:
            failures.append(f'clearance_{index}')
    final_pose = _pose(scene, side); final_q = np.asarray(final_pose['joints'])
    posture_errors = [dict(joint=h['names'][i], range_rad=[a,b],
        violation_rad=float(abs(final_q[i]-np.clip(final_q[i],a,b))), weight=weight) for i,a,b,weight in postures]
    coupling_errors = [dict(joint=h['names'][i], reference_joint=h['names'][j],
        error_rad=float(final_q[i]-ratio*final_q[j]-offset), weight=weight) for i,j,ratio,offset,weight in couplings]
    return dict(pose=final_pose, targets=errors, distances=distances,
                posture_objectives=dict(soft=True, intervals=posture_errors, couplings=coupling_errors),
                constraints_satisfied=not failures, failure_reasons=failures,
                optimizer_success=optimizer_success, termination=termination,
                timed_out=timed_out, residual_evaluations=evaluations,
                wall_seconds=time.monotonic() - started,
                jacobian_method='analytic' if analytic else 'finite_difference',
                collision_scope='explicit_pairs_only' if pairs else 'not_checked')


def query(scene_path, initial_path, operation, spec):
    """A fresh MjData per call; input assets/official trials remain untouched."""
    if operation not in OPERATIONS:
        raise ValueError('Unknown kinematics operation: ' + str(operation))
    fields = {'side', 'pose'}
    if operation == 'ik':
        fields.update(('targets', 'solve_joints', 'solve_wrist', 'joint_ranges',
                       'reference_joints', 'joint_regularization', 'max_nfev', 'time_limit_s',
                       'wrist_translation_bound_m', 'wrist_rotation_bound_rad', 'clearance_pairs',
                       'posture_targets', 'joint_couplings'))
    elif operation == 'distance':
        fields.add('clearance_pairs')
    else:
        fields.add('points')
    _fields(spec, fields, operation)
    scene = Scene(scene_path, initial_path)
    side = spec.get('side', 'right')
    hand = scene.hand(side)
    _set_pose(scene, side, spec.get('pose', {}))
    if operation == 'ik':
        result = _ik(scene, side, spec)
    elif operation == 'distance':
        result = dict(distances=_distances(scene, _pairs(scene, spec.get('clearance_pairs', []))),
                      collision_scope='explicit_pairs_only')
    else:
        specs = spec.get('points')
        if not isinstance(specs, list) or not 1 <= len(specs) <= 64:
            raise ValueError('points must contain 1 to 64 body/site/geom queries')
        points = []
        for p in specs:
            _fields(p, ('body', 'site', 'geom', 'local_pos'), 'point')
            point = _point(scene, p)
            pos, rot = _transform(scene, point)
            row = dict(name=point['name'], kind=point['kind'], position=pos.tolist(), quaternion=_quat(rot).tolist())
            if operation == 'jacobian':
                jp, jr = _point_jacobian(scene, point, side)
                row.update(position_jacobian=jp.tolist(), rotation_jacobian=jr.tolist())
            points.append(row)
        result = dict(pose=_pose(scene, side), points=points)
        if operation == 'jacobian':
            result.update(columns=['root_vx', 'root_vy', 'root_vz', 'root_wx', 'root_wy', 'root_wz', *hand['names']],
                          input_convention='MuJoCo qvel: root linear world, root angular local; joint rates',
                          output_frame='world')
    return dict(operation=operation, geometry_only=True, dynamic_qualification=False,
                units='metres, radians; world positions; wxyz quaternions', **result)
