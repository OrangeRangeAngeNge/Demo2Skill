"""Placement on the union of convex collision pieces, not their bounding box.

Sample downward-facing object faces and intersect vertical lines with each
support piece. The cache uses geom-local coordinates and follows moving bodies.
Stability/release checks remain the evaluator's responsibility.
"""
import numpy as np
from scipy.spatial import ConvexHull
from ego2skill.common.runtime.mesh_placement import vertices


class MeshSupport:
    def __init__(self, model, data, destination, geoms, object_geoms):
        self.dest = destination
        self.parts = {g: ConvexHull(vertices(model, g)).equations for g in geoms}
        self.faces = {}
        for g in object_geoms:
            v = vertices(model, g)
            hull = ConvexHull(v)
            self.faces[g] = (v[hull.simplices], hull.equations[:, :3])
        self.floor = self.rim = 0.

    def measure(self, model, data, tolerance=.003):
        rot = data.xmat[self.dest].reshape(3, 3)
        origin = data.xpos[self.dest]
        samples = []
        for g, (faces, normals) in self.faces.items():
            r = rot.T @ data.geom_xmat[g].reshape(3, 3)
            t = rot.T @ (data.geom_xpos[g]-origin)
            bottom = faces[(normals @ r.T)[:, 2] < -1e-6]
            if len(bottom):
                samples.extend((bottom.reshape(-1, 3) @ r.T+t,
                                bottom.mean(axis=1) @ r.T+t))
        points = np.concatenate(samples)
        tops = np.full(len(points), -np.inf)
        for g, eq in self.parts.items():
            r = rot.T @ data.geom_xmat[g].reshape(3, 3)
            t = rot.T @ (data.geom_xpos[g]-origin)
            n = eq[:, :3] @ r.T
            offset = eq[:, 3]-n@t
            # Apply the same halfspaces in small batches, discarding points
            # already outside this convex piece. This avoids constructing the
            # dense object-samples x all-support-faces matrix every physics step.
            active=np.arange(len(points));hi=np.full(len(points),np.inf);lo=np.full(len(points),-np.inf)
            side=np.abs(n[:,2])<=1e-8
            order=np.r_[np.flatnonzero(side),np.flatnonzero(~side)]
            for start in range(0,len(order),8):
                if not len(active):break
                idx=order[start:start+8];normal=n[idx]
                rhs=-(points[active,:2]@normal[:,:2].T+offset[idx])
                rhs+=tolerance*np.linalg.norm(normal[:,:2],axis=1)
                up=normal[:,2]>1e-8;down=normal[:,2]<-1e-8;lateral=~(up|down)
                if up.any():hi[active]=np.minimum(hi[active],np.min(rhs[:,up]/normal[up,2],axis=1))
                if down.any():lo[active]=np.maximum(lo[active],np.max(rhs[:,down]/normal[down,2],axis=1))
                valid=(hi[active]>=lo[active])&np.all(rhs[:,lateral]>=-1e-9,axis=1)
                active=active[valid]
            tops[active]=np.maximum(tops[active],hi[active])
        covered = np.isfinite(tops)
        gaps = points[covered, 2]-tops[covered]
        upright = bool(rot[2, 2] > .85)
        no_penetration = bool(len(gaps) and gaps.min() >= -tolerance)
        near_surface = bool(len(gaps) and gaps.min() <= .012)
        floor = float(tops[covered].min()) if covered.any() else None
        return dict(ok=bool(covered.all() and no_penetration and near_surface and upright),
                    bottom_m=float(points[:, 2].min()), floor_m=floor, rim_m=floor,
                    supported_sample_fraction=float(covered.mean()),
                    minimum_surface_gap_m=float(gaps.min()) if len(gaps) else None,
                    upright=upright, geometry_method='collision_union_support',
                    sampled_geometry=True)
