"""Reference hand-only pick/squeeze policy. No mj_step, object writes or scene edits."""
import numpy as np
import mujoco
from ego2skill.tools.geometry import pad_frames, pad_state


def smooth(x):
    u=np.clip(x,0,1)
    return u*u*u*(10-15*u+6*u*u)


class SurfaceContactServo:
    """Local model features and a qualified entry are inputs, never inferred from names."""
    def __init__(self,scene,config):
        self.scene=scene;self.config=config;self.side=config['side'];self.hand=scene.hand(self.side)
        self.frames={f:v for f,v in pad_frames(scene,self.side).items() if f in config['anchors']};self.base=np.asarray(config['joints'],float)
        self.command=self.base.copy();self.last_update=None;self.last_time=None
        self.columns={f:np.array([i for i,n in enumerate(self.hand['names']) if '_'+f+'_' in n]) for f in self.frames}
        self.object=scene.m.body(config['object']).id;self.moving=scene.m.body(config['moving']).id
        self.joint=scene.m.joint(config['joint']).id
        self.object_bodies=set(scene.descendants(self.object));self.hand_bodies=set(self.hand['bodies'])
        self.force_rotation=np.asarray(config['rotation']);self.fk=mujoco.MjData(scene.m)
        self.limits=np.array([.03 if n.endswith('_AA') or n.endswith('pinky_CMC') else .65 for n in self.hand['names']])

    def export_state(self):
        return dict(command=self.command.tolist(),last_update=self.last_update,last_time=self.last_time)

    def restore_state(self,value):
        q=np.asarray(value['command'],float)
        if q.shape!=self.base.shape or not np.isfinite(q).all():raise ValueError('Invalid squeeze checkpoint')
        self.command=q.copy();self.last_update=value['last_update'];self.last_time=value['last_time']

    def step(self,t,dt,target):
        if not np.isfinite(t) or not np.isfinite(dt) or not 0<dt<=.01:raise ValueError('Use finite time and a physics timestep <=10 ms')
        if self.last_time is not None and t<self.last_time-1e-9:raise ValueError('Policy time moved backwards')
        self.last_time=float(t);s=self.scene;m,d=s.m,s.d;c=self.config;h=self.hand
        force={f:0. for f in self.frames}
        for ci,contact in enumerate(d.contact):
            a,b=int(m.geom_bodyid[contact.geom1]),int(m.geom_bodyid[contact.geom2])
            if not ((a in self.hand_bodies and b in self.object_bodies) or (b in self.hand_bodies and a in self.object_bodies)):continue
            finger=next((f for f in self.frames if f in (m.body(a if a in self.hand_bodies else b).name or '')),None)
            if finger:
                wrench=np.zeros(6);mujoco.mj_contactForce(m,d,ci,wrench);force[finger]+=max(0,float(wrench[0]))
        if self.last_update is None or t-self.last_update>=.01-1e-9:
            self.last_update=float(t)
            # Desired articulated pose on scratch data, preserving the real free base.
            self.fk.qpos[:]=d.qpos;self.fk.mocap_pos[:]=d.mocap_pos;self.fk.mocap_quat[:]=d.mocap_quat
            self.fk.qpos[m.jnt_qposadr[self.joint]]=target;mujoco.mj_forward(m,self.fk)
            for finger,frame in self.frames.items():
                ids=self.columns[finger];point,_=pad_state(s,frame)
                body=m.body(c['contact_bodies'][finger]).id if 'contact_bodies' in c else (self.object if finger=='thumb' else self.moving)
                normal=np.asarray(c['normals'][finger]);anchor=np.asarray(c['anchors'][finger])
                pressure=np.clip((force[finger]-(4 if finger=='thumb' else 1.5))*.0003,-.0015,.002)
                desired=self.fk.xpos[body]+self.fk.xmat[body].reshape(3,3)@(anchor+normal*pressure)
                velocity=(desired-point)*c.get('gain_per_s',6.)
                if force[finger]>8:
                    localR=d.xmat[self.object].reshape(3,3).T@self.fk.xmat[body].reshape(3,3)
                    inward=-self.force_rotation@localR@normal
                    velocity-=inward*(max(0,float(velocity@inward))+.004)
                jac=np.zeros((3,m.nv));rot=np.zeros_like(jac);mujoco.mj_jac(m,d,jac,rot,point,frame['body']);J=jac[:,h['dofs'][ids]]
                dq=J.T@np.linalg.solve(J@J.T+np.eye(3)*1e-5,velocity)
                self.command[ids]+=np.clip(dq*.01,-.006,.006)
            self.command=np.clip(self.command,np.maximum(h['bounds'][:,0],self.base-self.limits),np.minimum(h['bounds'][:,1],self.base+self.limits))
        return self.command.copy(),dict(time=float(t),target_angle=float(target),actual_angle=float(d.qpos[m.jnt_qposadr[self.joint]]),forces_N=force)
