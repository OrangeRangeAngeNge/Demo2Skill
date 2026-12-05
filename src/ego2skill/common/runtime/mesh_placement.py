"""Sampled cavity test for upright containers made of convex collision pieces.

Horizontal flood fill distinguishes an enclosed cavity from the material and
from the outside. No visual mesh/AABB is treated as a hollow container. The
cached field lives in destination-body coordinates and follows rigid motion.
"""
import mujoco
import numpy as np
from scipy.ndimage import binary_fill_holes, distance_transform_edt, map_coordinates
from scipy.spatial import ConvexHull


def vertices(model, g):
    kind = int(model.geom_type[g]); s = model.geom_size[g]
    if kind == mujoco.mjtGeom.mjGEOM_MESH:
        mesh = int(model.geom_dataid[g]); a = int(model.mesh_vertadr[mesh])
        return np.array(model.mesh_vert[a:a + model.mesh_vertnum[mesh]], dtype=float)
    if kind == mujoco.mjtGeom.mjGEOM_BOX:
        return np.array(np.meshgrid(*[[-v, v] for v in s])).reshape(3, -1).T
    if kind in (mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_SPHERE,
                mujoco.mjtGeom.mjGEOM_ELLIPSOID, mujoco.mjtGeom.mjGEOM_CAPSULE):
        theta = np.linspace(0, 2*np.pi, 64, endpoint=False)
        if kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
            return np.array([[s[0]*np.cos(t), s[0]*np.sin(t), z]
                             for z in [-s[1], s[1]] for t in theta])
        phi = np.linspace(0, np.pi, 25)
        v = np.array([[np.sin(p)*np.cos(t), np.sin(p)*np.sin(t), np.cos(p)]
                      for p in phi for t in theta])
        v *= s if kind == mujoco.mjtGeom.mjGEOM_ELLIPSOID else s[0]
        if kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
            v[:, 2] += np.sign(v[:, 2])*s[1]
        return v
    raise ValueError(f'Unsupported finite collision geometry for cavity: {kind}')


class MeshCavity:
    def __init__(self, model, data, destination, geoms, object_geoms):
        self.dest = destination
        rot = data.xmat[destination].reshape(3, 3); origin = data.xpos[destination]
        parts = []
        for g in geoms:
            v = vertices(model, g) @ data.geom_xmat[g].reshape(3, 3).T
            v = (v + data.geom_xpos[g] - origin) @ rot
            parts.append((v, ConvexHull(v).equations))
        all_v = np.concatenate([v for v, _ in parts])
        # Bound allocation for unusually large furniture. Report the resolution.
        self.step = max(.001, float(np.max(np.ptp(all_v, axis=0)))/192)
        self.origin = all_v.min(axis=0) - 2*self.step
        axes = [np.arange(self.origin[i], all_v[:, i].max()+2*self.step,
                          self.step) for i in range(3)]
        solid = np.zeros(tuple(map(len, axes)), dtype=bool)
        for v, eq in parts:
            ids = [np.flatnonzero((axis >= v[:, i].min()-1e-8) &
                                 (axis <= v[:, i].max()+1e-8)) for i, axis in enumerate(axes)]
            if any(len(x) == 0 for x in ids):
                continue
            xy = np.array(np.meshgrid(axes[0][ids[0]], axes[1][ids[1]], indexing='ij')).reshape(2, -1).T
            # Work one z slice/plane at a time instead of allocating points x faces.
            for iz in ids[2]:
                mask = np.ones(len(xy), bool)
                for n in eq:
                    mask &= xy @ n[:2] + axes[2][iz]*n[2]+n[3] <= 1e-8
                solid[np.ix_(ids[0], ids[1], [iz])] |= mask.reshape(len(ids[0]), len(ids[1]), 1)
        cavity = np.zeros_like(solid)
        for iz in range(len(axes[2])):
            cavity[:, :, iz] = binary_fill_holes(solid[:, :, iz]) & ~solid[:, :, iz]
        # An open-ended tube is not a supported receptacle.
        cavity &= np.maximum.accumulate(solid, axis=2)
        levels = np.flatnonzero(cavity.any(axis=(0, 1)))
        if not len(levels):
            raise ValueError('Collision geometry has no resolved enclosed cavity (solid or open-sided destination)')
        self.floor = float(axes[2][levels[0]] - self.step/2)
        self.rim = float(axes[2][levels[-1]] + self.step/2)
        self.last_level = int(levels[-1])
        # Continue the rim cross-section upward: protruding objects are allowed,
        # while an object entirely above the rim is rejected separately.
        cavity[:, :, self.last_level+1:] = cavity[:, :, self.last_level, None]
        self.field = ((distance_transform_edt(cavity)-distance_transform_edt(~cavity))*self.step).astype(np.float32)
        self.samples = {}
        for g in object_geoms:
            v = vertices(model, g); hull = ConvexHull(v)
            faces = v[hull.simplices]
            self.samples[g] = np.concatenate([v[hull.vertices], faces.mean(axis=1),
                                               (faces[:, 0]+faces[:, 1])/2,
                                               (faces[:, 1]+faces[:, 2])/2,
                                               (faces[:, 2]+faces[:, 0])/2])

    def measure(self, model, data, tolerance):
        rot = data.xmat[self.dest].reshape(3, 3); origin = data.xpos[self.dest]
        points = np.concatenate([(v @ data.geom_xmat[g].reshape(3, 3).T +
                                  data.geom_xpos[g]-origin) @ rot
                                 for g, v in self.samples.items()])
        lower = float(points[:, 2].min()); upper = float(points[:, 2].max())
        coords = (points-self.origin)/self.step
        coords[:, 2] = np.minimum(coords[:, 2], self.last_level)
        clearance = map_coordinates(self.field, coords.T, order=1, mode='constant', cval=-1.)
        excess = float(max(0., -clearance.min()))
        upright = bool(rot[2, 2] > .85)
        return dict(ok=bool(excess <= tolerance and lower <= self.rim+tolerance and upright),
                    lateral_excess_m=excess, bottom_m=lower, floor_m=self.floor, rim_m=self.rim,
                    above_rim_m=max(0., upper-self.rim), upright=upright,
                    geometry_method='collision_cavity_grid', grid_resolution_m=self.step,
                    sampled_geometry=True)
