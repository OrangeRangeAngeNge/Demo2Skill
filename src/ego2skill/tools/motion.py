"""Input: poses, tracks or joint targets. Output: rigid transforms, mapped curves and opt-in skill proposals."""
from pathlib import Path
import json
import hashlib
from scipy.interpolate import PchipInterpolator, CubicHermiteSpline
from ego2skill.scene_state import joints, set_joints, body_pose, external_joint_targets

import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from .io import array, pose


def rotation(q):
    return Rotation.from_quat(np.asarray(q)[..., [1, 2, 3, 0]])


def quaternion(r):
    return r.as_quat()[..., [3, 0, 1, 2]]


def sample(time, poses, at):
    time = np.asarray(time, float)
    poses = array(poses, (len(time), 7), 'poses')
    if len(time) < 2 or not np.isfinite(time).all() or np.any(np.diff(time) <= 0):
        raise ValueError('Need at least two strictly increasing finite times')
    for p in poses:
        pose(p)
    at = np.clip(at, time[0], time[-1])
    return np.concatenate([np.stack([np.interp(at, time, poses[:, k]) for k in range(3)], axis=-1),
                           quaternion(Slerp(time, rotation(poses[:, 3:]))(at))], axis=-1)


def native_coverage(time, valid, requested):
    """Do not silently bridge invalid native infiller outputs or clamp unobserved time."""
    query=np.atleast_1d(np.asarray(requested,float))
    if not np.isfinite(query).all() or not len(query):raise ValueError('Invalid requested hand times')
    lo,hi=float(query.min()),float(query.max())
    if lo<time[0]-1e-8 or hi>time[-1]+1e-8:
        raise ValueError('Requested time outside native HaWoR source clock')
    a=max(0,int(np.searchsorted(time,lo,side='right')-1));b=min(len(time),int(np.searchsorted(time,hi,side='left'))+1)
    if not valid[a:b].all():raise ValueError('Native HaWoR has invalid frames in requested interval; review or trim the interval')


def tracked(path, time, anchor_time, anchor_pose, mapping):
    """Align observations at acquisition; never silently mix world/camera axes."""
    with np.load(path, allow_pickle=False) as data:
        t, p = data['time'], data['poses']
        if str(data['coordinate_frame']) != mapping['coordinate_frame']:
            raise ValueError('Track/mapping coordinate frames differ')
        valid = np.isfinite(p).all(axis=1) & (np.linalg.norm(p[:, 3:], axis=1) > 1e-6)
        if 'confidence' in data:
            valid &= data['confidence'] > 0
        if 'presence' in data:
            valid &= data['presence'].astype(bool)
        native=bool(data.get('native_infiller',False))
        direct=np.asarray(data.get('direct',valid),bool)
        infilled=np.asarray(data.get('infilled',np.zeros(len(t),bool)),bool)
        if native:native_coverage(t,valid,np.r_[np.atleast_1d(time),anchor_time])
    indices = np.flatnonzero(valid)
    if not len(indices):
        raise ValueError('Entirely unusable hand track')
    p = p[valid].copy(); t = t[valid]
    p[:, 3:] /= np.linalg.norm(p[:, 3:], axis=1)[:, None]
    if len(t) == 1:
        t = np.array([t[0] - 1, t[0] + 1]); p = np.repeat(p, 2, axis=0)
    observed = sample(t, p, time); origin = sample(t, p, anchor_time)
    r = array(mapping['rotation'], (3, 3), 'mapping rotation')
    scale = float(mapping['scale'])
    if not np.isfinite(scale) or scale <= 0 or not np.allclose(r.T @ r, np.eye(3), atol=1e-5) or not np.isclose(np.linalg.det(r), 1):
        raise ValueError('Mapping needs positive scale and proper rotation')
    anchor = pose(anchor_pose); basis = Rotation.from_matrix(r)
    observed[:, :3] = anchor[:3] + scale * (observed[:, :3] - origin[:3]) @ r.T
    observed[:, 3:] = quaternion(basis * rotation(observed[:, 3:]) * rotation(origin[3:]).inv() * basis.inv() * rotation(anchor[3:]))
    report=dict(observed_indices=indices.tolist(),padding='nearest usable pose',
                missing_interior='linear position / shortest-arc rotation; estimated')
    if native:report.update(observed_indices=np.flatnonzero(direct&valid).tolist(),
                            infilled_indices=np.flatnonzero(infilled).tolist(),padding='none',missing_interior='native motion infiller only')
    return observed,report


def source_time(context, program, time):
    """Input: editable execution clock. Output: source-video time for reference images/cameras only."""
    return np.interp(time, program['interval'], context.get('episode_interval', program['interval']))


def speed_peaks(program):
    """Measure both hands' authored peaks for feedback; never limit or retime commands."""
    linear = angular = 0.
    for hand in program['hands'].values():
        t = np.asarray(hand['time'], float)
        p = np.asarray(hand['poses'], float)
        dt = np.diff(t)
        if len(dt) == 0 or np.any(dt <= 0):
            raise ValueError('Speed measurement needs strictly increasing times')
        linear = max(linear, float(np.max(np.linalg.norm(np.diff(p[:, :3], axis=0), axis=1)/dt)))
        angular = max(angular, float(np.max((rotation(p[:-1, 3:]).inv()*rotation(p[1:, 3:])).magnitude()/dt)))
    return dict(authored_linear_peak_m_s=linear, authored_angular_peak_rad_s=angular)


# Preserved skill vocabulary shares the same quaternion implementation.
rotations = rotation
wxyz = quaternion

def compose_pose(a,b):
    return np.r_[np.asarray(a[:3])+rotations(a[3:]).apply(b[:3]),wxyz(rotations(a[3:])*rotations(b[3:]))]


def inverse_pose(a):
    r=rotations(a[3:]).inv()
    return np.r_[r.apply(-np.asarray(a[:3])),wxyz(r)]


def complete_endpoints(time, poses, valid, max_gap_s):
    """Short boundary gaps: extrapolate a local multi-frame velocity, never relabel observations."""
    poses=poses.copy();estimated=np.zeros(len(time),dtype=bool)
    observed=np.flatnonzero(valid)
    if len(observed)<2:return poses,estimated
    for leading in (True,False):
        anchor=observed[0] if leading else observed[-1]
        missing=np.arange(anchor) if leading else np.arange(anchor+1,len(time))
        if not len(missing):continue
        if max(abs(time[missing]-time[anchor]))>max_gap_s+1e-9:continue
        near=observed[abs(time[observed]-time[anchor])<=.2+1e-9]
        near=near[:6] if leading else near[-6:]
        if len(near)<2:near=observed[:2] if leading else observed[-2:]
        dt=time[near]-time[anchor];den=float(dt@dt)
        velocity=dt@(poses[near,:3]-poses[anchor,:3])/den
        base=rotations(poses[anchor,3:])
        omega=dt@((base.inv()*rotations(poses[near,3:])).as_rotvec())/den
        delta=time[missing]-time[anchor]
        poses[missing,:3]=poses[anchor,:3]+delta[:,None]*velocity
        poses[missing,3:]=wxyz(base*Rotation.from_rotvec(delta[:,None]*omega))
        estimated[missing]=True
    return poses,estimated


def load_track(path, *, fps=None, camera_static=False, camera_to_world=None,
               min_confidence=.5, max_gap_s=.25, source_interval_s=None, camera_relative=False):
    """Read standard NPZ/JSON or per-frame external camera layout (explicit camera policy)."""
    path=Path(path)
    if path.suffix=='.npz':
        with np.load(path,allow_pickle=False) as data: raw={k:data[k] for k in data.files}
    else: raw=json.loads(path.read_text())
    if 'objects' in raw:
        if fps is None or not np.isfinite(fps) or fps<=0: raise ValueError('Layout requires source video fps')
        if camera_relative and (camera_static or camera_to_world is not None):
            raise ValueError('Camera-relative observations cannot also request camera compensation')
        if not camera_relative and not camera_static and camera_to_world is None:
            raise ValueError('Camera-frame layout needs camera_to_world or explicit camera_static=true / camera_relative=true')
        rows=sorted(raw['objects'],key=lambda x:x.get('frame_idx',x.get('frame_index')))
        indices=np.array([x.get('frame_idx',x.get('frame_index')) for x in rows],int)
        time=indices/float(fps)
        poses=np.array([x['local_to_scene']['translation_camera_frame']+x['local_to_scene']['quat_wxyz_camera_frame'] for x in rows],float)
        confidence=np.array([float(x.get('confidence',1.)) if p[2]>0 else 0. for x,p in zip(rows,poses)])
        if camera_to_world is not None:
            frames=np.asarray(camera_to_world,dtype=float)
            matrices=np.repeat(frames[None],len(poses),axis=0) if frames.shape==(4,4) else frames[indices]
            if matrices.shape!=(len(poses),4,4) or not np.isfinite(matrices).all():raise ValueError('Invalid camera transforms')
            for i,T in enumerate(matrices):
                if not np.allclose(T[3],[0,0,0,1]) or not np.allclose(T[:3,:3].T@T[:3,:3],np.eye(3),atol=1e-5) or np.linalg.det(T[:3,:3])<.99:raise ValueError('Camera transform must be rigid')
                poses[i,:3]=T[:3,:3]@poses[i,:3]+T[:3,3]
                poses[i,3:]=wxyz(Rotation.from_matrix(T[:3,:3])*rotations(poses[i,3:]))
        frame='world' if camera_to_world is not None else ('camera' if camera_relative else 'static_camera')
    else:
        time=np.asarray(raw['time'],float);poses=np.asarray(raw['poses'],float)
        confidence=np.asarray(raw.get('confidence',np.ones(len(time))),float)
        frame=str(raw.get('coordinate_frame','world'))
        if frame not in ('world','static_camera','camera'):raise ValueError('Unknown track coordinate frame')
    if time.ndim!=1 or len(time)<2 or poses.shape!=(len(time),7) or confidence.shape!=time.shape:
        raise ValueError('Expected time[N], poses[N,7], confidence[N]')
    if not np.isfinite(time).all() or np.any(np.diff(time)<=0) or not np.isfinite(confidence).all():raise ValueError('Invalid timestamps/confidence')
    observed=(confidence>=min_confidence)&np.isfinite(poses).all(axis=1)&(np.linalg.norm(poses[:,3:],axis=1)>1e-8)
    hand_track=str(raw.get('estimator',''))=='hawor'
    observation_ids=np.flatnonzero(observed)
    native=bool(raw.get('native_infiller',False))
    if native:
        endpoint_estimated=np.zeros_like(observed)
    elif hand_track:
        if not len(observation_ids):
            raise ValueError('Hand track has no usable observations; rerun tracking or supply a reviewed hand track')
        # Missing hand frames are not task boundaries. Bridge interior gaps;
        # clamp exterior padding instead of extrapolating a hand off to infinity.
        first,last=observation_ids[[0,-1]]
        poses=poses.copy();poses[:first]=poses[first];poses[last+1:]=poses[last]
        sample_time=np.clip(time,time[first],time[last])
        poses[:,:3]=np.column_stack([np.interp(sample_time,time[observed],poses[observed,j]) for j in range(3)])
        poses[:,3:]=wxyz(Slerp(time[observed],rotations(poses[observed,3:]))(sample_time)) if len(observation_ids)>1 else poses[first,3:]
        endpoint_estimated=~observed
    else:
        poses,endpoint_estimated=complete_endpoints(time,poses,observed,max_gap_s)
    sample_indices=np.arange(len(time))
    if source_interval_s is not None:
        lo,hi=source_interval_s
        if not time[0]<=lo<hi<=time[-1]:raise ValueError('Source interval outside track')
        a=max(0,int(np.searchsorted(time,lo,side='right')-1));b=min(len(time),int(np.searchsorted(time,hi,side='left'))+1)
        time,poses,confidence=time[a:b],poses[a:b],confidence[a:b]
        sample_indices=sample_indices[a:b]
    valid=observed[sample_indices]|endpoint_estimated[sample_indices]
    if native:native_coverage(np.asarray(raw['time'],float),observed,[time[0],time[-1]])
    if not valid[0] or not valid[-1]:raise ValueError('Track endpoints must be observed; trim the source interval explicitly')
    good=time[valid]
    if not hand_track and np.any(np.diff(good)>max_gap_s):raise ValueError('Unobserved tracking gap exceeds max_gap_s; no silent extrapolation')
    # Missing interior samples are filled only within a bounded observed gap.
    pos=np.column_stack([np.interp(time,good,poses[valid,j]) for j in range(3)])
    rot=Slerp(good,rotations(poses[valid,3:]))(time) if len(good)>1 else rotations(np.repeat(poses[valid,3:],len(time),axis=0))
    report=dict(source=str(path.resolve()),coordinate_frame=frame,
        camera_motion_retained=(frame=='camera'),source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),sample_count=len(time),
        endpoint_estimation=dict(method='local_multiframe_constant_velocity',max_gap_s=max_gap_s,source_indices=sample_indices[endpoint_estimated[sample_indices]].tolist(),times_s=time[endpoint_estimated[sample_indices]].tolist(),observed=False),interpolated_indices=np.flatnonzero(~valid).tolist(),object_track=True)
    if hand_track:
        source_time=np.asarray(raw['time'],float)
        report['hand_visibility']=dict(first_time_s=float(source_time[observation_ids[0]]),last_time_s=float(source_time[observation_ids[-1]]),
            observed_source_indices=observation_ids.tolist(),estimated_source_indices=sample_indices[~observed[sample_indices]].tolist(),
            method='linear position / shortest-arc SLERP across missing frames; constant boundary padding',
            evidence='tracker usable observations, not independently verified image visibility',
            single_observation=len(observation_ids)==1)
        report['endpoint_estimation']['method']='constant boundary padding; excluded from visible motion where possible'
    if str(raw.get('estimator',''))=='hawor':
        report.update(estimator='hawor',object_track=False,track_kind='hawor_wrist_palm',
                      confidence_semantics='Finite model estimate; not calibrated observation probability')
        for key in ('detected','box_interpolated','direct','infilled'):
            if key not in raw:continue
            values=np.asarray(raw[key],bool)
            if values.shape!=np.asarray(raw['time']).shape:raise ValueError('Invalid HaWoR provenance mask')
            report[key+'_source_indices']=sample_indices[values[sample_indices]].tolist()
    if native:
        direct=np.asarray(raw['direct'],bool);filled=np.asarray(raw['infilled'],bool)
        visible=np.flatnonzero(direct&observed)
        report['hand_visibility'].update(observed_source_indices=visible.tolist(),
            first_time_s=float(raw['time'][visible[0]]) if len(visible) else None,
            last_time_s=float(raw['time'][visible[-1]]) if len(visible) else None,
            estimated_source_indices=sample_indices[filled[sample_indices]].tolist(),
            method='native bimanual motion infiller',evidence='direct reconstruction and infilled estimates remain distinct; neither verifies visibility')
        report['endpoint_estimation']['method']='native motion infiller; no boundary padding'
    return time,np.c_[pos,wxyz(rot)],report


def joint_curve(scene,body,frame,time):
    # FK lives in disposable planning data. Execution controls only the hand.
    saved=scene.d.qpos.copy();time=np.asarray(time,float);available=joints(scene)
    start=frame.get('start_joint_positions',{})
    target=external_joint_targets(scene,body,frame.get('release_joint_positions',frame['end_joint_positions']))
    keys=frame.get('joint_keyframes',[]);values={}
    for name,end in target.items():
        knots=[(time[0],start.get(name,available[name]['position']))]
        knots.extend((float(k['time_s']),float(k['positions'][name])) for k in keys if name in k['positions'] and time[0]<k['time_s']<time[-1])
        knots.append((time[-1],end));knots=sorted(dict(knots).items())
        values[name]=PchipInterpolator(*np.asarray(knots).T)(time) if len(knots)>1 else np.full(len(time),end)
    poses=[]
    try:
        for i in range(len(time)):
            set_joints(scene,{name:float(v[i]) for name,v in values.items()});poses.append(body_pose(scene,body))
    finally:
        scene.d.qpos[:]=saved
        import mujoco
        mujoco.mj_forward(scene.m,scene.d)
    return np.asarray(poses),dict(method='joint_fk',joints=list(target),time=time.tolist(),joint_positions={name:v.tolist() for name,v in values.items()},object_actuated=False)



# Optional motion skills use this node format; interpolation does not own execution.
def smooth(u):
    u = float(np.clip(u, 0., 1.))
    return u*u*u*(10.+u*(-15.+6.*u))

def slerp(a, b, u):
    a, b = np.asarray(a, float), np.asarray(b, float)
    dot = float(a@b)
    if dot < 0: b, dot = -b, -dot
    if dot > .9995: result = a+u*(b-a)
    else:
        theta = np.arccos(np.clip(dot, -1., 1.))
        result = (np.sin((1.-u)*theta)*a+np.sin(u*theta)*b)/np.sin(theta)
    return result/np.linalg.norm(result)

def sample_keyframes(nodes, t):
    """Position Hermite with optional endpoint velocities, otherwise minimum jerk."""
    if t <= nodes[0]['t']: return np.asarray(nodes[0]['pos']), np.asarray(nodes[0]['quat'])
    if t >= nodes[-1]['t']: return np.asarray(nodes[-1]['pos']), np.asarray(nodes[-1]['quat'])
    i = int(np.searchsorted([n['t'] for n in nodes], t, side='right')-1)
    a, b = nodes[i:i+2]; duration = b['t']-a['t']; u = (t-a['t'])/duration
    pa, pb = np.asarray(a['pos']), np.asarray(b['pos'])
    if 'velocity' in a or 'velocity' in b:
        va, vb = np.asarray(a.get('velocity', [0., 0., 0.])), np.asarray(b.get('velocity', [0., 0., 0.]))
        position = (2*u**3-3*u*u+1)*pa+(u**3-2*u*u+u)*duration*va
        position += (-2*u**3+3*u*u)*pb+(u**3-u*u)*duration*vb
        orientation_u = u
    else:
        orientation_u = smooth(u); position = pa+(pb-pa)*orientation_u
    return position, slerp(a['quat'], b['quat'], orientation_u)


def sample_joints(nodes, t, key="joints"):
    """PCHIP is C1 at sample boundaries and cannot overshoot joint limits."""
    x = np.array([n["t"] for n in nodes])
    y = np.array([n[key] for n in nodes])
    if t < x[0] - 1e-8 or t > x[-1] + 1e-8:
        raise ValueError("Reference does not cover requested time")
    curve = (
        CubicHermiteSpline(x, y, [n["velocity"] for n in nodes], axis=0)
        if all("velocity" in n for n in nodes)
        else PchipInterpolator(x, y, axis=0)
    )
    return curve(np.clip(t, x[0], x[-1]))
