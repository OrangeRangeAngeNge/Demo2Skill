"""Track a measured target frame with hand commands, never object teleportation."""
from copy import deepcopy
import numpy as np
from scipy.spatial.transform import Slerp
from ego2skill.orchestration.features import validate as feature, world, in_body, pose
from ego2skill.tools.motion import compose_pose, inverse_pose
from ego2skill.tools.motion import rotations, wxyz

SPEC=dict(owns=['wrist'],description='Bounded live target-relative wrist servo; existing grip servo retains fingers.')


def validate(scene,side,operation,object_name):
    op=deepcopy(operation)
    op['source_feature']=feature(scene,op['source_feature'])
    op['target_feature']=feature(scene,op['target_feature'])
    in_body(scene,op['source_feature'],object_name)
    nodes=op['relative_path'];times=np.asarray([n['progress'] for n in nodes],float)
    if len(times)<2 or not np.isfinite(times).all() or times[0]!=0 or times[-1]!=1 or np.any(np.diff(times)<=0):
        raise ValueError('relative_path requires increasing progress from 0 to 1')
    for n in nodes:n['pose']=pose(n['pose']).tolist()
    for k,default in [('max_linear_speed_m_s',.05),('max_angular_speed_rad_s',.5)]:
        op.setdefault(k,default)
        if not np.isfinite(op[k]) or op[k]<=0:raise ValueError('Invalid '+k)
    op['object']=object_name
    return op


def sample(op,u):
    ns=op['relative_path'];ts=np.asarray([n['progress'] for n in ns])
    i=min(len(ns)-2,max(0,int(np.searchsorted(ts,u)-1)))
    v=float(np.clip((u-ts[i])/(ts[i+1]-ts[i]),0,1))
    a=np.asarray(ns[i]['pose']);b=np.asarray(ns[i+1]['pose'])
    return np.r_[a[:3]+v*(b[:3]-a[:3]),wxyz(Slerp([0,1],rotations(np.array([a[3:],b[3:]])))(v))]


def step(scene,side,op,progress,base,previous,controller,elapsed,dt,cache,key,state):
    a,b=op.get('progress_interval',[0.,1.]);u=float(np.clip(a+(b-a)*progress,0,1))
    actual_source=world(scene,op['source_feature'])
    if 'source_to_wrist' not in state:
        qa=scene.hand(side)['root_qa']
        wrist=np.asarray(scene.d.qpos[qa:qa+7])
        state['source_to_wrist']=compose_pose(inverse_pose(actual_source),wrist).tolist()
    desired_source=compose_pose(world(scene,op['target_feature']),sample(op,u))
    desired=compose_pose(desired_source,state['source_to_wrist'])
    old=np.r_[previous['wrist_pos'],previous['wrist_quat']]
    delta=desired[:3]-old[:3];length=np.linalg.norm(delta)
    pos=old[:3]+delta*min(1.,op['max_linear_speed_m_s']*dt/max(length,1e-12))
    angle=(rotations(old[3:]).inv()*rotations(desired[3:])).magnitude()
    v=min(1.,op['max_angular_speed_rad_s']*dt/max(angle,1e-12))
    quat=wxyz(Slerp([0,1],rotations(np.array([old[3:],desired[3:]])))(v))
    return dict(wrist_pos=pos,wrist_quat=quat),dict(type='relative_servo',progress=u,
        position_error_m=float(np.linalg.norm(desired_source[:3]-actual_source[:3])),
        angle_error_rad=float((rotations(desired_source[3:]).inv()*rotations(actual_source[3:])).magnitude()),
        physical_success=False)
