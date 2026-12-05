"""Sharpa anatomical axes from neutral FK and positive middle-MCP flexion."""
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation

class MissingInitialObservation(ValueError):
    """No measured initial orientation; visual review must handle placement."""


def unit(v):
    v=np.asarray(v,float);n=np.linalg.norm(v)
    if v.shape!=(3,) or not np.isfinite(v).all() or n<1e-8:raise ValueError('Invalid anatomical direction')
    return v/n


def calibrate(scene,side):
    m=scene.m;h=scene.hand(side)
    def joint(f):
        return next((int(j) for j in h['joints'] if (m.joint(j).name or '').endswith(f+'_MCP_FE')),None)
    middle,index,pinky=[joint(f) for f in ('middle','index','pinky')]
    sites=[i for i in range(m.nsite) if int(m.site_bodyid[i]) in h['bodies'] and (m.site(i).name or '').endswith(side+'_middle_fingertip')]
    if None in (middle,index,pinky) or len(sites)!=1:return None
    d=mujoco.MjData(m);d.qpos[:]=scene.d.qpos
    d.qpos[h['root_qa']:h['root_qa']+7]=[0,0,0,1,0,0,0]
    d.qpos[h['qa']]=np.clip(np.zeros(len(h['qa'])),*h['bounds'].T)
    mujoco.mj_forward(m,d);tip=d.site_xpos[sites[0]].copy()
    forward=unit(tip-d.xanchor[middle]);radial=d.xanchor[index]-d.xanchor[pinky]
    radial=unit(radial-forward*np.dot(radial,forward))
    normal=unit(np.cross(radial,forward))
    d.qpos[m.jnt_qposadr[middle]]+=.1;mujoco.mj_forward(m,d)
    flex=d.site_xpos[sites[0]]-tip
    if np.dot(normal,flex)<0:normal=-normal
    if abs(float(np.dot(normal,unit(flex))))<.8:raise ValueError('Ambiguous palm flexion calibration')
    return dict(palm_normal=normal.tolist(),finger_forward=forward.tolist(),thumb_side=radial.tolist())


def source_axes(local,side):
    """HaWoR anatomical palm frame: X=pinky-to-index, Y=wrist-to-knuckles, Z=X cross Y."""
    with np.load(local['wrist_track'],allow_pickle=False) as d:
        if str(d.get('track_kind',''))!='hawor_wrist_palm' or str(d.get('coordinate_frame',''))!='camera':
            raise ValueError('Initial orientation check requires camera-space HaWoR anatomical palm frames')
        t=np.asarray(d['time']);i=int(np.argmin(abs(t)))
        if abs(t[i])>1e-5 or ('detected' in d and not bool(d['detected'][i])):
            raise MissingInitialObservation('No detected frame-0 hand orientation; cannot certify initial palm direction')
        q=np.asarray(d['poses'][i,3:],float)
        if not np.isfinite(q).all() or np.linalg.norm(q)<1e-8 or ('confidence' in d and float(d['confidence'][i])<.5):
            raise MissingInitialObservation('No valid frame-0 hand orientation; cannot certify initial palm direction')
    frame=np.asarray(local['mapping']['frame_rotation'],float)
    R=Rotation.from_quat(frame[[1,2,3,0]])*Rotation.from_quat(q[[1,2,3,0]])
    return dict(palm_normal=R.apply([0,0,1 if side=='right' else -1]).tolist(),
        finger_forward=R.apply([0,1,0]).tolist(),thumb_side=R.apply([1,0,0]).tolist())


def compare(actual,target):
    limits=dict(palm_normal=45.,finger_forward=60.,thumb_side=60.)
    errors={k:float(np.degrees(np.arccos(np.clip(unit(actual[k])@unit(target[k]),-1,1)))) for k in limits}
    return dict(passed=all(errors[k]<=limits[k] for k in limits),angle_errors_deg=errors,limits_deg=limits)


def reference(scene,local,side):
    axes=calibrate(scene,side)
    if axes is None:return None
    try:target=source_axes(local,side)
    except MissingInitialObservation:return None
    keys=('palm_normal','finger_forward','thumb_side')
    matrix=np.column_stack([target[k] for k in keys])@np.column_stack([axes[k] for k in keys]).T
    if not np.isclose(np.linalg.det(matrix),1.,atol=1e-5):raise ValueError('Anatomical handedness mismatch')
    q=Rotation.from_matrix(matrix).as_quat()[[3,0,1,2]]
    return dict(axes_root=axes,target_axes_world=target,suggested_wrist_quaternion_wxyz=q.tolist(),
        source='Tracked anatomical palm at frame 0, camera-to-scene frame_rotation; no endpoint warp',
        calibration='Neutral FK, index/pinky MCP anchors, palm sign from positive middle MCP flexion',
        limitation='Simulation axes are geometric; target orientation remains an estimated video observation')
