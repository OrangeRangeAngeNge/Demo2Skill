"""Input: native 1D flex + frozen geometric outcome. Output: cord length or loaded winding checks."""
import numpy as np
import mujoco
from .contact import bodies


def topology(model, name):
    f = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_FLEX, name)
    if f < 0:
        raise ValueError('Unknown native flex: '+str(name))
    if model.flex_dim[f] != 1:
        raise ValueError('Cord outcome requires a 1D flex')
    start = int(model.flex_vertadr[f]); count = int(model.flex_vertnum[f])
    address = int(model.flex_elemdataadr[f]); size = int(model.flex_elemnum[f])
    return f, slice(start, start+count), model.flex_elem[address:address+2*size].reshape(-1, 2)


def validate(model, goal):
    _, vertices, edges = topology(model, goal['flex'])
    if goal['metric'] == 'length':
        if not np.isfinite([goal['value'], goal['tolerance']]).all() or not 0 < goal['tolerance'] < goal['value']:
            raise ValueError('Length goal needs positive value and smaller positive tolerance')
    elif goal['metric'] == 'winding':
        model.body(goal['body'])
        axis = np.asarray(goal['axis_local'], float); point = np.asarray(goal['point_local_m'], float)
        if axis.shape != (3,) or point.shape != (3,) or not np.isfinite(np.r_[axis, point]).all() or np.linalg.norm(axis) < 1e-8:
            raise ValueError('Winding goal needs finite body-local point and nonzero axis')
        if not np.isfinite([goal['min_abs_winding'], goal['min_force_N']]).all() or min(goal['min_abs_winding'], goal['min_force_N']) <= 0:
            raise ValueError('Winding needs positive winding and actual contact-force thresholds')
        if not np.all(np.bincount(edges.ravel(), minlength=vertices.stop-vertices.start) == 2):
            raise ValueError('Winding requires a closed cord')
    else:
        raise ValueError('Native cord metrics: length or winding')


def measure(model, data, goal):
    """Actual winding is geometric; qualification additionally requires load-bearing cord/body contact."""
    f, span, edges = topology(model, goal['flex']); points = data.flexvert_xpos[span]
    if goal['metric'] == 'length':
        actual = float(np.linalg.norm(points[edges[:, 1]]-points[edges[:, 0]], axis=1).sum())
        return dict(actual=actual, passed=abs(actual-goal['value']) <= goal['tolerance'])
    b = model.body(goal['body']).id; rotation = data.xmat[b].reshape(3, 3)
    local = (points-data.xpos[b]) @ rotation-np.asarray(goal['point_local_m'])
    axis = np.asarray(goal['axis_local'], float); axis /= np.linalg.norm(axis)
    unit = np.eye(3)[np.argmin(np.abs(axis))]; first = np.cross(axis, unit); first /= np.linalg.norm(first)
    second = np.cross(axis, first); xy = np.c_[local @ first, local @ second]
    p, q = xy[edges[:, 0]], xy[edges[:, 1]]
    winding = float(np.arctan2(p[:, 0]*q[:, 1]-p[:, 1]*q[:, 0], (p*q).sum(axis=1)).sum()/(2*np.pi))
    descendants = {b}
    for i in range(b+1, model.nbody):
        if int(model.body_parentid[i]) in descendants:
            descendants.add(i)
    force = 0.
    for i, contact in enumerate(data.contact):
        for side in (0, 1):
            if contact.flex[side] == f and bodies(model, contact, 1-side) & descendants:
                wrench = np.zeros(6); mujoco.mj_contactForce(model, data, i, wrench); force += max(0., float(wrench[0]))
    clear_axis = np.min(np.linalg.norm(xy, axis=1)) > 1e-7
    return dict(actual=winding, contact_force_N=force, passed=bool(clear_axis and abs(winding) >= goal['min_abs_winding'] and force >= goal['min_force_N']))
