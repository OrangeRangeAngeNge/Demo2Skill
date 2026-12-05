"""Opt-in articulated squeeze: hand-only contact-point tracking, no object actuation."""
from copy import deepcopy
import numpy as np
import mujoco


def validate(scene, side, operation, object_name):
    op=deepcopy(operation)
    if op.get('type')!='squeeze':raise ValueError('Unknown in-hand operation')
    m=scene.m; joint=m.joint(op['joint']).id
    if int(m.jnt_type[joint]) not in (2,3):raise ValueError('Squeeze needs a scalar hinge/slide')
    assembly=set(scene.descendants(m.body(object_name).id))
    if int(m.jnt_bodyid[joint]) not in assembly:raise ValueError('Squeeze joint is outside held assembly')
    nodes=np.asarray(op['targets'],float)
    if nodes.ndim!=2 or nodes.shape[1]!=2 or len(nodes)<2 or not np.isfinite(nodes).all() or nodes[0,0]!=0 or nodes[-1,0]!=1 or np.any(np.diff(nodes[:,0])<=0):
        raise ValueError('Squeeze targets are increasing [normalized held progress, joint value] pairs spanning 0..1')
    if m.jnt_limited[joint] and (np.any(nodes[:,1]<m.jnt_range[joint,0]) or np.any(nodes[:,1]>m.jnt_range[joint,1])):raise ValueError('Squeeze target outside joint limits')
    span=np.asarray(op.get('progress_interval',[0.,1.]),float)
    if span.shape!=(2,) or not np.isfinite(span).all() or not 0<=span[0]<span[1]<=1:raise ValueError('Invalid squeeze progress interval')
    if not op.get('drivers'):raise ValueError('Squeeze needs explicit driving fingers')
    for finger,point in op['drivers'].items():
        if finger not in ('thumb','index','middle','ring','pinky'):raise ValueError('Unknown driving finger')
        body=m.body(point['body']).id
        if body not in set(scene.descendants(int(m.jnt_bodyid[joint]))):raise ValueError('Driving contact must belong to the moving part')
        value=np.asarray(point['point'],float)
        if value.shape!=(3,) or not np.isfinite(value).all():raise ValueError('Contact point must be body-local XYZ metres')
    if op.get('controller')=='surface_contact':
        contacts={**op.get('supports',{}),**op['drivers']}
        if set(op.get('supports',{})) & set(op['drivers']):raise ValueError('Finger has two contact roles')
        for finger,contact in contacts.items():
            if finger not in ('thumb','index','middle','ring','pinky'):raise ValueError('Unknown contact finger')
            if m.body(contact['body']).id not in assembly:raise ValueError('Contact outside held assembly')
            point=np.asarray(contact['point'],float);normal=np.asarray(contact['normal'],float)
            if point.shape!=(3,) or normal.shape!=(3,) or not np.isfinite([point,normal]).all() or np.linalg.norm(normal)<1e-9:raise ValueError('Contact needs finite local point and outward normal')
            contact['normal']=(normal/np.linalg.norm(normal)).tolist()
        op.setdefault('gain_per_s',2.)
    elif op.get('controller') not in (None,'jacobian'):raise ValueError('Unknown squeeze controller')
    for key,default in [('joint_speed_rad_s',.6),('joint_offset_rad',.5),('max_force_N',12.),('gain_per_s',8.),('damping',.01)]:
        op.setdefault(key,default)
        if not np.isfinite(op[key]) or op[key]<=0:raise ValueError('Invalid '+key)
    op['object']=object_name
    return op


def attach(phase, side, frame, source_interval, held_interval):
    """Normalize progress so whole-program retiming requires no new clock handling."""
    if phase['hands'][side]['mode']!='held':return
    operations=list(frame.get('hand_operations',[]))
    if frame.get('in_hand_operation'):operations.append(frame['in_hand_operation'])
    active=[]
    for definition in operations:
        op=deepcopy(definition)
        a,b=op.get('source_interval',held_interval);lo,hi=source_interval
        if hi<=a+1e-8 or lo>=b-1e-8:continue
        op['progress_interval']=[float(np.clip((lo-a)/(b-a),0,1)),float(np.clip((hi-a)/(b-a),0,1))]
        active.append(op)
    if len(active)>1:raise ValueError('Overlapping hand operations; split stages or compose an explicit controller')
    if active:phase['hands'][side]['in_hand_operation']=active[0]


def apply(scene, side, op, progress, base, previous, controller, dt):
    """One bounded Jacobian step for moving-part pad contacts; support fingers unchanged."""
    from ego2skill.tools.geometry import pad_frames, pad_state
    m,d=scene.m,scene.d;h=scene.hand(side)
    u0,u1=op.get('progress_interval',[0.,1.]);u=float(np.clip(u0+(u1-u0)*progress,0,1))
    nodes=np.asarray(op['targets']);i=min(len(nodes)-2,max(0,int(np.searchsorted(nodes[:,0],u)-1)))
    v=np.clip((u-nodes[i,0])/(nodes[i+1,0]-nodes[i,0]),0,1);v=v**3*(10-15*v+6*v*v)
    target=float(nodes[i,1]+v*(nodes[i+1,1]-nodes[i,1]))
    joint=m.joint(op['joint']).id;adr=m.jnt_qposadr[joint]
    # FK on disposable data. Runtime object state is never written.
    scratch=getattr(scene,'_squeeze_fk_data',None)
    if scratch is None:
        scratch=mujoco.MjData(m);scene._squeeze_fk_data=scratch
    scratch.qpos[:]=d.qpos;scratch.mocap_pos[:]=d.mocap_pos;scratch.mocap_quat[:]=d.mocap_quat
    scratch.qpos[adr]=target;mujoco.mj_forward(m,scratch)
    result=np.asarray(base).copy();frames=pad_frames(scene,side);feedback={}
    for f,anchor in op['drivers'].items():
        cols=controller.finger_columns[f];pt,_=pad_state(scene,frames[f]);body=m.body(anchor['body']).id
        goal=scratch.xpos[body]+scratch.xmat[body].reshape(3,3)@np.asarray(anchor['point'])
        force,axes=controller._normal_observation(d,f)
        velocity=(goal-pt)*op['gain_per_s']
        if force>op['max_force_N']:
            inward=sum((w*n for w,_,n,_ in axes),np.zeros(3));inward/=max(np.linalg.norm(inward),1e-12)
            velocity-=inward*(max(0.,float(velocity@inward))+.005)
        jac=np.zeros((3,m.nv));rot=np.zeros_like(jac);mujoco.mj_jac(m,d,jac,rot,pt,frames[f]['body'])
        J=jac[:,h['dofs'][cols]];dq=J.T@np.linalg.solve(J@J.T+np.eye(3)*op['damping']**2,velocity)
        step=op['joint_speed_rad_s']*dt
        requested=np.asarray(previous)[cols]+np.clip(dq*dt,-step,step)
        closed=np.asarray(controller.handle['closed'])[cols]
        desired=np.clip(requested,np.maximum(h['bounds'][cols,0],closed-op['joint_offset_rad']),np.minimum(h['bounds'][cols,1],closed+op['joint_offset_rad']))
        result[cols]=desired
        # Driving fingers must not accumulate competing constant-force offsets.
        controller.offset[cols]=0
        feedback[f]=dict(force_N=float(force),pad_error_m=float(np.linalg.norm(goal-pt)))
    return result,dict(type='squeeze',joint=op['joint'],target=target,actual=float(d.qpos[adr]),error=float(target-d.qpos[adr]),drivers=feedback,progress=u)


def surface_step(scene,side,op,progress,base,elapsed,dt,cache,key):
    """Per-grasp servo state; wrist path and physical simulation remain executor-owned."""
    from ego2skill.common.runtime.squeeze_servo import SurfaceContactServo
    u0,u1=op.get('progress_interval',[0.,1.]);u=float(np.clip(u0+(u1-u0)*progress,0,1))
    nodes=np.asarray(op['targets']);i=min(len(nodes)-2,max(0,int(np.searchsorted(nodes[:,0],u)-1)))
    v=np.clip((u-nodes[i,0])/(nodes[i+1,0]-nodes[i,0]),0,1);v=v**3*(10-15*v+6*v*v)
    target=float(nodes[i,1]+v*(nodes[i+1,1]-nodes[i,1]))
    if key not in cache:
        contacts={**op.get('supports',{}),**op['drivers']};obj=op['object']
        config=dict(side=side,object=obj,moving=scene.m.body(scene.m.jnt_bodyid[scene.m.joint(op['joint']).id]).name,joint=op['joint'],joints=list(base),rotation=scene.d.xmat[scene.m.body(obj).id].reshape(3,3).tolist(),anchors={f:c['point'] for f,c in contacts.items()},normals={f:c['normal'] for f,c in contacts.items()},contact_bodies={f:c['body'] for f,c in contacts.items()},gain_per_s=op['gain_per_s'])
        cache[key]=SurfaceContactServo(scene,config)
    result,report=cache[key].step(elapsed,dt,target)
    report.update(type='squeeze',controller='surface_contact',joint=op['joint'],progress=u)
    return result,report
