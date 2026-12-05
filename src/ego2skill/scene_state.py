"""Scene state shared by planning, endpoint previews and episode handoffs."""
from pathlib import Path
import numpy as np
import mujoco

STATE_FIELDS=('qpos','qvel','act','ctrl','mocap_pos','mocap_quat','eq_active',
              'qacc_warmstart','qfrc_applied','xfrc_applied','userdata')


def save(scene,path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(path,**{k:getattr(scene.d,k).copy() for k in STATE_FIELDS},time=float(scene.d.time))
    return str(path.resolve())


def body_articulation(scene, body):
    """Classify kinematic attachment, independent of names or resting contacts."""
    m=scene.m;bid=m.body(body).id;chain=[];free_root=None
    while bid:
        for j in range(int(m.body_jntadr[bid]),int(m.body_jntadr[bid]+m.body_jntnum[bid])):
            kind=int(m.jnt_type[j])
            if kind==int(mujoco.mjtJoint.mjJNT_FREE):free_root=m.body(bid).name
            elif kind in (int(mujoco.mjtJoint.mjJNT_HINGE),int(mujoco.mjtJoint.mjJNT_SLIDE)):
                chain.append(m.joint(j).name)
        bid=int(m.body_parentid[bid])
    return dict(attachment='free_assembly' if free_root else 'world_attached',
                free_root=free_root,ancestor_joints=chain)


def external_joint_targets(scene, body, targets):
    """Only world-attached ancestor joints can drive a grasped body's wrist arc.

    Internal joints of a portable assembly belong to in-hand operation; they
    must not replace its lifting/carrying trajectory or qualification test.
    """
    topology=body_articulation(scene,body)
    if topology['free_root']:return {}
    return {name:value for name,value in (targets or {}).items() if name in topology['ancestor_joints']}


def joints(scene):
    m,d=scene.m,scene.d;result={};hand_bodies=set()
    for side in ('left','right'):
        root=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_JOINT,side+'_root')
        if root>=0:hand_bodies.update(scene.descendants(m.jnt_bodyid[root]))
    for j in range(m.njnt):
        name=m.joint(j).name or ''
        if int(m.jnt_bodyid[j]) in hand_bodies:continue
        if int(m.jnt_type[j]) not in (2,3):continue
        result[name]=dict(body=m.body(m.jnt_bodyid[j]).name,type='hinge' if m.jnt_type[j]==3 else 'slide',
             position=float(d.qpos[m.jnt_qposadr[j]]),range=m.jnt_range[j].tolist() if m.jnt_limited[j] else None,
             axis=m.jnt_axis[j].tolist(),anchor_m=m.jnt_pos[j].tolist(),
             articulation=body_articulation(scene,m.body(m.jnt_bodyid[j]).name))
    return result


def set_joints(scene,positions):
    """Disposable FK placement, never an object controller during dynamics."""
    available=joints(scene)
    for name,value in (positions or {}).items():
        if name not in available:raise ValueError('Unknown scene hinge/slide: '+name)
        value=float(value);limits=available[name]['range']
        if not np.isfinite(value) or limits and not limits[0]<=value<=limits[1]:
            raise ValueError('Joint position outside range: '+name)
        j=scene.m.joint(name).id;scene.d.qpos[scene.m.jnt_qposadr[j]]=value
    mujoco.mj_forward(scene.m,scene.d)


def body_pose(scene,name):
    b=scene.m.body(name).id
    return np.r_[scene.d.xpos[b],scene.d.xquat[b]].tolist()
