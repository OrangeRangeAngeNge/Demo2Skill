"""Shared collision and placement geometry; no dynamics loop."""
import numpy as np
import mujoco

def descendants(model, root):
    ids = {int(root)}
    for b in range(root+1, model.nbody):
        if int(model.body_parentid[b]) in ids: ids.add(b)
    return ids


def collision_geoms(model, body):
    bodies=descendants(model,body)
    # Explicit contact pairs may activate a geom with zero collision masks.
    paired = set(np.asarray(model.pair_geom1).tolist()+np.asarray(model.pair_geom2).tolist())
    return [g for g in range(model.ngeom) if int(model.geom_bodyid[g]) in bodies and
            (model.geom_contype[g] or model.geom_conaffinity[g] or g in paired)]


def geom_support(model, data, geom, direction):
    """Exact support of a primitive (or convex mesh) along a world direction."""
    n=np.asarray(direction,float); rot=data.geom_xmat[geom].reshape(3,3)
    v=rot.T@n; size=model.geom_size[geom]; kind=int(model.geom_type[geom])
    if kind == mujoco.mjtGeom.mjGEOM_SPHERE: radius=size[0]*np.linalg.norm(v)
    elif kind == mujoco.mjtGeom.mjGEOM_BOX: radius=np.abs(v)@size
    elif kind == mujoco.mjtGeom.mjGEOM_ELLIPSOID: radius=np.linalg.norm(v*size)
    elif kind == mujoco.mjtGeom.mjGEOM_CAPSULE: radius=size[0]*np.linalg.norm(v)+size[1]*abs(v[2])
    elif kind == mujoco.mjtGeom.mjGEOM_CYLINDER: radius=size[0]*np.linalg.norm(v[:2])+size[1]*abs(v[2])
    elif kind == mujoco.mjtGeom.mjGEOM_MESH:
        mesh=int(model.geom_dataid[geom]); start=int(model.mesh_vertadr[mesh]); count=int(model.mesh_vertnum[mesh])
        radius=np.max(model.mesh_vert[start:start+count]@v)
    else: raise ValueError(f'Unsupported placement geometry: {kind}')
    return float(n@data.geom_xpos[geom]+radius)


def object_support(model,data,geoms,direction):
    return max(geom_support(model,data,g,direction) for g in geoms)


class PlacementGeometry:
    """Derive container inner planes or support footprint from scene geometry."""
    def __init__(self,model,data,object_id,destination_id,relation):
        self.obj=collision_geoms(model,object_id); self.dest=destination_id
        self.relation=relation; self.planes=[]; self.floor=0.; self.rim=0.; self.cavity=None
        rot=data.xmat[destination_id].reshape(3,3); origin=data.xpos[destination_id]
        geoms=collision_geoms(model,destination_id)
        descriptors=[]
        for g in geoms:
            pos=rot.T@(data.geom_xpos[g]-origin); r=rot.T@data.geom_xmat[g].reshape(3,3)
            kind=int(model.geom_type[g]); size=model.geom_size[g].copy()
            descriptors.append((g,pos,r,kind,size))
        if relation == 'inside':
            floors=[]; walls=[]
            for g,pos,r,kind,size in descriptors:
                if kind == mujoco.mjtGeom.mjGEOM_CYLINDER and abs(r[2,2])>.95 and size[1]<size[0]:
                    floors.append((float(pos[2]+size[1]), g))
                elif kind == mujoco.mjtGeom.mjGEOM_BOX:
                    vertical=int(np.argmax(np.abs(r[2])))
                    horizontal=[i for i in range(3) if i!=vertical]
                    if size[vertical] < min(size[horizontal]):
                        floors.append((float(pos[2]+np.abs(r[2])@size),g))
                    else:
                        axis=min(horizontal,key=lambda i:size[i]); n=r[:,axis].copy(); n[2]=0.
                        norm=np.linalg.norm(n)
                        if norm<.9: continue
                        n/=norm
                        if n@pos<0: n=-n
                        walls.append((n,float(n@pos-size[axis]),float(pos[2]+np.abs(r[2])@size)))
            if not floors or len(walls)<3 or any(x[3] == mujoco.mjtGeom.mjGEOM_MESH for x in descriptors):
                from ego2skill.common.runtime.mesh_placement import MeshCavity
                self.cavity=MeshCavity(model,data,destination_id,geoms,self.obj)
                self.floor=self.cavity.floor; self.rim=self.cavity.rim
                return
            self.floor=min(floors)[0]; self.rim=min(w[2] for w in walls)
            self.planes=[(n,offset) for n,offset,_ in walls]
        else:
            if any(x[3] == mujoco.mjtGeom.mjGEOM_MESH for x in descriptors):
                from ego2skill.common.runtime.mesh_support import MeshSupport
                self.cavity=MeshSupport(model,data,destination_id,geoms,self.obj)
                return
            # Select the highest upward-facing primitive supporting surface.
            top,g=max((geom_support(model,data,g,rot[:,2])-rot[:,2]@origin,g) for g in geoms)
            item=next(x for x in descriptors if x[0]==g); _,pos,r,kind,size=item
            self.floor=float(top); self.rim=float(top)
            if kind == mujoco.mjtGeom.mjGEOM_BOX:
                vertical=int(np.argmax(np.abs(r[2])))
                for axis in range(3):
                    if axis==vertical: continue
                    n=r[:,axis]
                    self.planes += [(n,float(n@pos+size[axis])),(-n,float(-n@pos+size[axis]))]
            elif kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
                # Inscribed regular polygon conservatively checks a round support.
                for theta in np.linspace(0,2*np.pi,64,endpoint=False):
                    n=r@np.array([np.cos(theta),np.sin(theta),0.])
                    self.planes.append((n,float(n@pos+size[0]*np.cos(np.pi/64))))
            else: raise ValueError('On evaluation requires a box or cylinder support')

    def measure(self,model,data,tolerance=.003):
        if self.cavity is not None:
            return self.cavity.measure(model,data,tolerance)
        rot=data.xmat[self.dest].reshape(3,3); origin=data.xpos[self.dest]
        excess=max(object_support(model,data,self.obj,rot@n)-(rot@n)@origin-offset for n,offset in self.planes)
        z=rot[:,2]
        lower=-object_support(model,data,self.obj,-z)-z@origin
        upper=object_support(model,data,self.obj,z)-z@origin
        upright=float(rot[2,2])>.85
        floor_ok=lower>=self.floor-tolerance
        vertical_ok=lower<=self.rim+tolerance if self.relation=='inside' else abs(lower-self.floor)<=.012
        return dict(ok=bool(excess<=tolerance and floor_ok and vertical_ok and upright),
                    lateral_excess_m=float(excess), bottom_m=float(lower), floor_m=self.floor,
                    rim_m=self.rim, above_rim_m=float(max(0.,upper-self.rim)), upright=bool(upright))


