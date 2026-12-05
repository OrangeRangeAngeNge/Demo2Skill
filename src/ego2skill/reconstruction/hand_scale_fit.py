"""One-dimensional scene-scale fit against fixed metric hand points; no image/agent calls."""
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from scipy.optimize import least_squares, minimize_scalar
from .scene import build


def translate_hand(local, observed, k, visible=None):
    """Fixed MANO shape/pose, fit ONLY translation to HaWoR-implied image joints."""
    def project(points):
        q = points @ k.T
        return q[:, :2] / q[:, 2, None]
    target = project(observed)
    visible = np.ones(len(local),bool) if visible is None else np.asarray(visible,bool)
    if visible.sum()<6:raise ValueError("Too few in-image hand nodes")
    edges = [(0, i) for i in [5, 9, 13, 17]]
    ratio = np.median([np.linalg.norm(local[b]-local[a])/np.linalg.norm(observed[b]-observed[a]) for a,b in edges])
    seed = observed[0] * ratio
    def residual(value):
        translation = np.r_[value[:2], np.exp(value[2])]
        points = local + translation
        return (project(points)[visible]-target[visible]).ravel()
    fit = least_squares(residual, np.r_[seed[:2],np.log(max(seed[2],.05))], bounds=([-5,-5,np.log(.05)],[5,5,np.log(5)]), loss='soft_l1', f_scale=3)
    translation = np.r_[fit.x[:2],np.exp(fit.x[2])]
    points = local + translation
    if not fit.success or np.any(points[:,2] <= .01):
        raise ValueError('Fixed-MANO translation fit failed')
    return translation, float(np.sqrt(np.mean(residual(fit.x)**2)))


def fit_scale(query, count, bounds=(.25,4), max_spread=.15, max_interval_ratio=1.5, train_indices=None):
    """query(s, frame)->5x2 signed pad/object gaps in metres, one row per digit."""
    if count<3 or len(bounds)!=2 or not np.isfinite(bounds).all() or not 0<bounds[0]<bounds[1]:
        raise ValueError('Need at least three observations and finite positive scale bounds')
    train=list(range(0,count,2)) if train_indices is None else list(train_indices)
    validation=[i for i in range(count) if i not in train]
    if not train or not validation:raise ValueError("Need independent fit and validation frames")
    def frame_loss(s, i):
        gaps = query(s,i)
        contact = np.sort(np.min(np.abs(gaps),axis=1))[:2]
        intrusion = np.minimum(gaps+.002,0)
        return float(np.mean((contact/.005)**2) + np.mean((intrusion/.002)**2))
    def score(s):
        return float(np.median([frame_loss(s,i) for i in train]))
    grid = np.geomspace(*bounds,49)
    costs = np.array([score(s) for s in grid])
    best = int(np.argmin(costs))
    lo,hi = grid[max(0,best-1)],grid[min(len(grid)-1,best+1)]
    fit = minimize_scalar(score,bounds=(lo,hi),method='bounded',options={'xatol':1e-5})
    value = float(fit.x)
    individual = []
    for i in range(count):
        values = np.array([frame_loss(s,i) for s in grid]);j=int(np.argmin(values))
        r=minimize_scalar(lambda s:frame_loss(s,i),bounds=(grid[max(0,j-1)],grid[min(48,j+1)]),method='bounded')
        individual.append(float(r.x))
    spread = float(1.4826*np.median(np.abs(np.array(individual)-np.median(individual)))/value)
    # A profile interval is a sensitivity diagnostic, NOT a statistical confidence interval.
    accepted = grid[costs <= score(value)+1]
    interval = [float(min(accepted.min(initial=value),value)),float(max(accepted.max(initial=value),value))]
    frame_scores = [frame_loss(value,i) for i in range(count)]
    passed = bool(fit.success and best not in (0,48) and count>=3 and spread<=max_spread and interval[1]/interval[0]<=max_interval_ratio and np.quantile(frame_scores,.8)<=4)
    return dict(scale=value,passed=passed,train_indices=train,validation_indices=validation,per_frame_scales=individual,relative_mad=spread,low_cost_scale_interval=interval,
                frame_scores=frame_scores,grid=grid.tolist(),costs=costs.tolist(),objective=score(value))


class SurfaceQuery:
    """Unscaled authored colliders queried geometrically; never steps simulation."""
    def __init__(self, scene, records, output):
        import mujoco
        self.mujoco=mujoco;self.records=records
        build(scene,output)
        xml=ET.parse(Path(output)/'scene.xml')
        body=ET.SubElement(xml.find('worldbody'),'body',name='scale_distance_probe',mocap='true')
        ET.SubElement(body,'geom',name='scale_distance_probe',type='sphere',size='.02',contype='0',conaffinity='0')
        self.m=mujoco.MjModel.from_xml_string(ET.tostring(xml.getroot(),encoding='unicode'));self.d=mujoco.MjData(self.m)
        self.d.qpos[:]=np.load(Path(output)/'initial_state.npz')['qpos']
        self.m.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
        self.probe=self.m.geom('scale_distance_probe').id
        self.mocap=int(self.m.body_mocapid[self.m.geom_bodyid[self.probe]])
        for record in records:
            names=set(record['objects'])
            for part in scene['bodies']:
                if part.get('parent') in names:names.add(part['name'])
            ids={self.m.body(n).id for n in names}
            record['geoms']=[i for i in range(self.m.ngeom) if self.m.geom_bodyid[i] in ids and (self.m.geom_contype[i] & 1 or self.m.geom_conaffinity[i] & 1)]
            if not record['geoms']:raise ValueError('No target collision surfaces')

    def distances(self, scale, index, points, radius):
        r=self.records[index];pose=np.array(r['camera']['camera_to_world'])
        world=pose[:3,3]+np.asarray(points)@pose[:3,:3].T/scale
        self.m.geom_size[self.probe,0]=radius/scale
        result=[]
        for point in world:
            self.d.mocap_pos[self.mocap]=point
            self.mujoco.mj_forward(self.m,self.d)
            result.append(scale*min(self.mujoco.mj_geomDistance(self.m,self.d,g,self.probe,1/scale,None) for g in r['geoms']))
        return np.asarray(result)

    def __call__(self, scale, index):
        r=self.records[index]
        # Distal joint and tip per digit; two DISTINCT digits must explain support.
        points=r['joints'][[3,4,7,8,11,12,15,16,19,20]]
        return self.distances(scale,index,points,.004).reshape(5,2)
