"""Body-local interaction frames; shared by planners, compilers and feedback.

Metres and wxyz. +Z is the approach/working axis, +X fixes roll/key orientation.
No scene mutation and no implicit bounding-box-centre feature estimation.
"""
import numpy as np
from ego2skill.tools.motion import compose_pose, inverse_pose

IDENTITY = [0., 0., 0., 1., 0., 0., 0.]


def pose(value):
    p = np.asarray(value, float)
    if p.shape != (7,) or not np.isfinite(p).all() or not np.isclose(np.linalg.norm(p[3:]), 1., atol=1e-5):
        raise ValueError('Interaction pose requires finite xyz + unit wxyz')
    return p


def validate(scene, feature):
    result = dict(feature)
    scene.m.body(result['body'])
    result['pose'] = pose(result.get('pose', IDENTITY)).tolist()
    return result


def world(scene, feature):
    f = validate(scene, feature); b = scene.m.body(f['body']).id
    return compose_pose(np.r_[scene.d.xpos[b], scene.d.xquat[b]], f['pose'])


def in_body(scene, feature, body):
    """Only rigid descendants can define a fixed source feature on held body."""
    f = validate(scene, feature); bid = scene.m.body(body).id; child = scene.m.body(f['body']).id
    while child != bid:
        if child == 0 or scene.m.body_jntnum[child]:
            raise ValueError('Source feature must be rigidly attached to held body; use an operation controller for moving parts')
        child = int(scene.m.body_parentid[child])
    base = np.r_[scene.d.xpos[bid], scene.d.xquat[bid]]
    return compose_pose(inverse_pose(base), world(scene, f))


def object_goal(scene, body, source, target, relative=IDENTITY):
    """T_world_object = T_world_target * T_target_source * inv(T_object_source)."""
    return compose_pose(compose_pose(world(scene, target), pose(relative)), inverse_pose(in_body(scene, source, body)))
