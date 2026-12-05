"""Input: model/state. Output: disposable geometry, fingertip contacts and pad frames; no execution."""
import os
from pathlib import Path
os.environ.setdefault('MUJOCO_GL', 'egl')
import mujoco
import numpy as np
from ego2skill.common.runtime.contact_geometry import descendants
from ego2skill.orchestration.hand_axes import unit
FINGERS = ('thumb', 'index', 'middle', 'ring', 'pinky')

class Scene:
    def __init__(self, scene_path, initial_path=None):
        self.path = Path(scene_path).resolve()
        from ego2skill.common.model_cache import load_model
        self.m = load_model(self.path)
        self.d = mujoco.MjData(self.m)
        self._hands = {}
        if initial_path:
            with np.load(initial_path, allow_pickle=False) as state:
                from .state import restore
                restore(self.m, self.d, state)
        mujoco.mj_forward(self.m, self.d)

    def name(self, kind, ident):
        return mujoco.mj_id2name(self.m, kind, int(ident)) or f'unnamed_{int(ident)}'

    def descendants(self, body):
        ids = {int(body)}
        for b in range(int(body) + 1, self.m.nbody):
            if int(self.m.body_parentid[b]) in ids:
                ids.add(b)
        return sorted(ids)

    def hand(self, side):
        if side not in ('right', 'left'):
            raise ValueError('Hand must be right or left')
        if side in self._hands:
            return self._hands[side]
        root_joint = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, f'{side}_root')
        if root_joint < 0 or int(self.m.jnt_type[root_joint]) != int(mujoco.mjtJoint.mjJNT_FREE):
            raise ValueError(f'Missing floating hand joint {side}_root')
        root = int(self.m.jnt_bodyid[root_joint])
        bodies = self.descendants(root)
        acts, joints = [], []
        for a in range(self.m.nu):
            if int(self.m.actuator_trntype[a]) != int(mujoco.mjtTrn.mjTRN_JOINT):
                continue
            j = int(self.m.actuator_trnid[a, 0])
            if int(self.m.jnt_bodyid[j]) in bodies:
                if int(self.m.jnt_type[j]) not in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)):
                    raise ValueError('Only scalar hand actuator joints are supported')
                acts.append(a); joints.append(j)
        if not joints or len(joints) != len(set(joints)):
            raise ValueError(f'Missing or duplicate actuated joints for {side}')
        target = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, f'{side}_target')
        if target < 0 or self.m.body_mocapid[target] < 0:
            raise ValueError(f'Missing mocap wrist target for {side}')
        bounds = self.m.jnt_range[joints].copy()
        for i, (j, a) in enumerate(zip(joints, acts)):
            if not self.m.jnt_limited[j]:
                bounds[i] = (-np.pi, np.pi)
            if self.m.actuator_ctrllimited[a]:
                bounds[i, 0] = max(bounds[i, 0], self.m.actuator_ctrlrange[a, 0])
                bounds[i, 1] = min(bounds[i, 1], self.m.actuator_ctrlrange[a, 1])
        hand = dict(acts=np.asarray(acts, dtype=int), joints=np.asarray(joints, dtype=int),
            qa=self.m.jnt_qposadr[joints].copy(), dofs=self.m.jnt_dofadr[joints].copy(),
            names=[self.name(mujoco.mjtObj.mjOBJ_JOINT, j) for j in joints], bounds=bounds,
            root=root, root_qa=int(self.m.jnt_qposadr[root_joint]),
            mocap=int(self.m.body_mocapid[target]), bodies=bodies)
        self._hands[side] = hand
        return hand

    def pose(self, side, pos, quat_wxyz, q):
        h = self.hand(side)
        pos, quat, q = np.asarray(pos, dtype=float), np.asarray(quat_wxyz, dtype=float), np.asarray(q, dtype=float)
        if pos.shape != (3,) or quat.shape != (4,) or q.shape != (len(h['joints']),):
            raise ValueError('Invalid pose shape')
        if not all(np.isfinite(x).all() for x in (pos, quat, q)) or np.linalg.norm(quat) < 1e-12:
            raise ValueError('Invalid pose values')
        quat = quat / np.linalg.norm(quat)
        self.d.qpos[h['root_qa']:h['root_qa']+7] = np.r_[pos, quat]
        self.d.qpos[h['qa']] = q
        self.d.ctrl[h['acts']] = q
        self.d.mocap_pos[h['mocap']] = pos
        self.d.mocap_quat[h['mocap']] = quat
        mujoco.mj_forward(self.m, self.d)

    def park(self, side=None):
        sides = ('right', 'left') if side is None else (side,)
        for which in sides:
            h = self.hand(which)
            x = 1. if which == 'right' else -1.
            self.pose(which, [x, -1., 1.], [1., 0., 0., 0.], np.clip(np.zeros(len(h['joints'])), *h['bounds'].T))
            root_dof = int(self.m.jnt_dofadr[int(self.m.body_jntadr[h['root']])])
            self.d.qvel[root_dof:root_dof+6] = 0
            self.d.qvel[h['dofs']] = 0
        mujoco.mj_forward(self.m, self.d)

    def distance(self, geom1, geom2, maximum=.5):
        """Signed MuJoCo geometry distance and closest surface points."""
        def ident(g):
            i = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_GEOM, g) if isinstance(g, str) else int(g)
            if not 0 <= i < self.m.ngeom:
                raise ValueError(f'Unknown geom {g}')
            return i
        points = np.zeros(6)
        distance = mujoco.mj_geomDistance(self.m, self.d, ident(geom1), ident(geom2), float(maximum), points)
        return dict(distance=float(distance), fromto=points.tolist(), clipped=bool(distance >= maximum))

    def body_jacobian(self, body, point=None, side=None):
        """World-space position/orientation Jacobians at a body point."""
        b = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, body) if isinstance(body, str) else int(body)
        if not 0 <= b < self.m.nbody:
            raise ValueError(f'Unknown body {body}')
        jp, jr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
        mujoco.mj_jac(self.m, self.d, jp, jr, self.d.xpos[b] if point is None else np.asarray(point), b)
        if side:
            h = self.hand(side)
            root_j = int(self.m.body_jntadr[h['root']])
            root_dof = int(self.m.jnt_dofadr[root_j])
            cols = np.r_[np.arange(root_dof, root_dof + 6), h['dofs']]
            return jp[:, cols], jr[:, cols]
        return jp, jr

    def render(self, path, lookat=None, azimuth=135, elevation=-30, distance=.7):
        import cv2
        path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
        if lookat is None:
            hands = set(self.hand('right')['bodies'] + self.hand('left')['bodies'])
            objects = [b for b in range(1, self.m.nbody) if int(self.m.body_parentid[b]) == 0
                and b not in hands and self.m.body_mocapid[b] < 0 and self.m.body_jntnum[b] > 0]
            lookat = np.mean(self.d.xpos[objects], axis=0) if objects else [0, .2, .05]
        cam = mujoco.MjvCamera()
        cam.lookat[:] = lookat; cam.azimuth = azimuth; cam.elevation = elevation; cam.distance = distance
        # Respect each model's framebuffer capacity, without changing model options.
        width, height = min(960, int(self.m.vis.global_.offwidth)), min(720, int(self.m.vis.global_.offheight))
        with mujoco.Renderer(self.m, width=width, height=height) as renderer:
            renderer.update_scene(self.d, camera=cam)
            if not cv2.imwrite(str(path), cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)):
                raise OSError(f'Cannot write {path}')
        return str(path.resolve())

    def describe(self):
        m, d = self.m, self.d
        def arr(value): return np.asarray(value).tolist()
        bodies = []
        for b in range(1, m.nbody):
            geoms = []
            for g in range(int(m.body_geomadr[b]), int(m.body_geomadr[b] + m.body_geomnum[b])):
                geoms.append(dict(id=g, name=self.name(mujoco.mjtObj.mjOBJ_GEOM, g),
                    type=mujoco.mjtGeom(int(m.geom_type[g])).name.removeprefix('mjGEOM_').lower(),
                    size=arr(m.geom_size[g]), pos=arr(d.geom_xpos[g]), quat=self._geom_quat(g),
                    local_pos=arr(m.geom_pos[g]), local_quat=arr(m.geom_quat[g]),
                    rotation_matrix=arr(d.geom_xmat[g].reshape(3, 3)),
                    contype=int(m.geom_contype[g]), conaffinity=int(m.geom_conaffinity[g]),
                    friction=arr(m.geom_friction[g]), margin=float(m.geom_margin[g])))
            bodies.append(dict(id=b, name=self.name(mujoco.mjtObj.mjOBJ_BODY, b),
                parent=int(m.body_parentid[b]), pos=arr(d.xpos[b]), quat=arr(d.xquat[b]),
                mass=float(m.body_mass[b]), subtree_mass=float(m.body_subtreemass[b]),
                mocap=int(m.body_mocapid[b]), geoms=geoms))
        hands = {}
        for side in ('right', 'left'):
            hands[side] = {k: arr(v) if isinstance(v, np.ndarray) else v for k, v in self.hand(side).items()}
            hands[side]['ranges'] = hands[side]['bounds']
        physics = dict(mujoco_version=mujoco.__version__, timestep=float(m.opt.timestep),
            gravity=arr(m.opt.gravity), integrator=mujoco.mjtIntegrator(int(m.opt.integrator)).name,
            cone=int(m.opt.cone), iterations=int(m.opt.iterations), noslip_iterations=int(m.opt.noslip_iterations),
            impratio=float(m.opt.impratio), tolerance=float(m.opt.tolerance),
            disableflags=int(m.opt.disableflags), enableflags=int(m.opt.enableflags),
            dof_armature=arr(m.dof_armature), dof_damping=arr(m.dof_damping),
            actuator_gainprm=arr(m.actuator_gainprm), actuator_biasprm=arr(m.actuator_biasprm),
            actuator_forcelimited=arr(m.actuator_forcelimited), actuator_forcerange=arr(m.actuator_forcerange),
            actuator_ctrllimited=arr(m.actuator_ctrllimited), actuator_ctrlrange=arr(m.actuator_ctrlrange),
            joint_actuatorfrclimited=arr(m.jnt_actfrclimited), joint_actuatorfrcrange=arr(m.jnt_actfrcrange),
            equality_solref=arr(m.eq_solref), equality_solimp=arr(m.eq_solimp),
            pair_friction=arr(m.pair_friction), pair_solref=arr(m.pair_solref), pair_solimp=arr(m.pair_solimp),
            pair_dim=arr(m.pair_dim))
        cameras = [dict(name=self.name(mujoco.mjtObj.mjOBJ_CAMERA, c), pos=arr(d.cam_xpos[c]),
            rotation_matrix=arr(d.cam_xmat[c].reshape(3,3)), fovy=float(m.cam_fovy[c]),
            frame='MuJoCo camera local +X right, +Y up, -Z forward') for c in range(m.ncam)]
        # Input: flex topology and actual state. Output: inspectable deforming vertices, not rigid pose proxies.
        flexes = []
        for f in range(m.nflex):
            start = int(m.flex_vertadr[f]); end = start+int(m.flex_vertnum[f])
            address = int(m.flex_elemdataadr[f]); count = int(m.flex_elemnum[f])
            dim = int(m.flex_dim[f])
            flexes.append(dict(name=self.name(mujoco.mjtObj.mjOBJ_FLEX, f), dim=dim,
                vertex_positions_m=arr(d.flexvert_xpos[start:end]),
                vertex_body_ids=arr(m.flex_vertbodyid[start:end]),
                elements=arr(m.flex_elem[address:address+count*(dim+1)].reshape(count, dim+1))))
        return dict(scene=str(self.path), units='metres, radians; world poses; wxyz quaternion',
            nq=m.nq, nv=m.nv, nu=m.nu, bodies=bodies, hands=hands, physics=physics, cameras=cameras,
            flexes=flexes)

    def _geom_quat(self, geom):
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, self.d.geom_xmat[geom])
        return q.tolist()


class CollisionContact:
    def __init__(self, model, force_threshold=.01):
        self.m = model
        self.force_threshold = float(force_threshold)
        self.paired = set(map(int, np.r_[model.pair_geom1, model.pair_geom2]))
        self._mapping, self._objects = {}, {}

    def _collidable(self, geom):
        return bool(self.m.geom_contype[geom] or self.m.geom_conaffinity[geom] or geom in self.paired)

    def mapping(self, side):
        if side not in ('left', 'right'):
            raise ValueError('Invalid hand side')
        if side in self._mapping:
            return self._mapping[side]
        root = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, side + '_root')
        if root < 0:
            raise ValueError('Missing hand root: ' + side)
        hand_bodies = descendants(self.m, int(self.m.jnt_bodyid[root]))
        result = {}
        for finger in FINGERS:
            geoms = []
            for g in range(self.m.ngeom):
                body = int(self.m.geom_bodyid[g])
                if body not in hand_bodies or not self._collidable(g):
                    continue
                bn = (self.m.body(body).name or '').lower()
                gn = (self.m.geom(g).name or '').lower()
                named_tip = finger in gn.split('_') and 'fingertip' in gn.split('_')
                distal_body = finger in bn.split('_') and bn.endswith(('_dp', '_distal', '_fingertip'))
                if named_tip or distal_body:
                    geoms.append(g)
            result[finger] = dict(collision_geom_ids=geoms,
                body_ids=sorted({int(self.m.geom_bodyid[g]) for g in geoms}),
                collision_geoms=[self.m.geom(g).name or f'unnamed_{g}' for g in geoms],
                region='distal collision geometry', supported=bool(geoms))
        self._mapping[side] = result
        return result

    def object_geoms(self, name):
        if name not in self._objects:
            body = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, name)
            if body < 1:
                raise ValueError('Unknown object body: ' + str(name))
            bodies = descendants(self.m, body)
            self._objects[name] = [g for g in range(self.m.ngeom)
                                  if int(self.m.geom_bodyid[g]) in bodies and self._collidable(g)]
        return self._objects[name]

    def measure(self, data, side, object_name, fingers):
        fingers = tuple(fingers)
        if not fingers or any(f not in FINGERS for f in fingers):
            raise ValueError('Expected explicit required finger names')
        mapping = self.mapping(side)
        objects = set(self.object_geoms(object_name))
        from .contact import bodies as contact_bodies
        object_bodies = set(descendants(self.m, self.m.body(object_name).id))
        has_flex = bool(object_bodies.intersection(map(int, self.m.flex_vertbodyid)))
        result = {}
        for finger in fingers:
            proxies = set(mapping[finger]['collision_geom_ids'])
            force = 0.
            for index, contact in enumerate(data.contact):
                a, b = int(contact.geom1), int(contact.geom2)
                hit = (a in proxies and b in objects) or (b in proxies and a in objects)
                if has_flex:
                    hit |= (a in proxies and bool(contact_bodies(self.m, contact, 1) & object_bodies))
                    hit |= (b in proxies and bool(contact_bodies(self.m, contact, 0) & object_bodies))
                if hit:
                    wrench = np.zeros(6)
                    mujoco.mj_contactForce(self.m, data, index, wrench)
                    force += max(0., float(wrench[0]))
            supported = bool(proxies and (objects or has_flex))
            status = ('unsupported_collision_geometry' if not supported else
                      'qualified' if force > self.force_threshold else 'no_load_bearing_pad_contact')
            result[finger] = dict(collision_force_N=force, status=status, map=mapping[finger])
        return dict(qualified=all(v['status'] == 'qualified' for v in result.values()),
                    fingers=result, contact_basis='collision_proxy', visual_gap_assessed=False,
                    force_threshold_N=self.force_threshold)


def pad_frames(scene, side):
    """Calibrate the flexor pad side from positive terminal-joint flexion.

    The contact point lies on the distal-pad mesh surface (or distal capsule
    proxy when capsule collision mode is selected). Calibration uses a disposable state.
    """
    m = scene.m
    h = scene.hand(side)
    d = mujoco.MjData(m)
    d.qpos[:] = scene.d.qpos
    d.qpos[h["root_qa"] : h["root_qa"] + 7] = [0, 0, 0, 1, 0, 0, 0]
    d.qpos[h["qa"]] = np.clip(np.zeros(len(h["qa"])), *h["bounds"].T)
    mujoco.mj_forward(m, d)
    frames = {}
    for f, row in CollisionContact(m).mapping(side).items():
        mesh_pads = [g for g in row["collision_geom_ids"]
                     if "actual_" in (m.geom(g).name or "")
                     and "_elastomer_" in (m.geom(g).name or "")]
        if mesh_pads:
            g = mesh_pads[0]
        else:
            g = next(g for g in row["collision_geom_ids"]
                     if "fingertip_collision" in (m.geom(g).name or ""))
            if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_CAPSULE:
                raise ValueError("Pad adapter requires distal mesh pads or a distal capsule proxy")
        body = int(m.geom_bodyid[g])
        j = next(
            j
            for j in h["joints"]
            if (m.joint(j).name or "").endswith(f + ("_IP" if f == "thumb" else "_DIP"))
        )
        site = next(
            i
            for i in range(m.nsite)
            if int(m.site_bodyid[i]) == body
            and (m.site(i).name or "").endswith(f + "_fingertip")
        )
        normal = unit(np.cross(d.xaxis[j], d.site_xpos[site] - d.xanchor[j]))
        B = d.xmat[body].reshape(3, 3)
        local = unit(B.T @ normal)
        if mesh_pads:
            from ego2skill.reconstruction.hand_collision import pad_support
            g, center = pad_support(m, mesh_pads, local)
        else:
            G = d.geom_xmat[g].reshape(3, 3)
            long = G[:, 2]
            normal = unit(normal - long * (normal @ long))
            local = B.T @ normal
            center = m.geom_pos[g] + local * m.geom_size[g, 0]
        frames[f] = dict(body=body, geom=g, center_local=center, normal_local=local)
    return frames


def pad_state(scene, frame):
    R = scene.d.xmat[frame["body"]].reshape(3, 3)
    return scene.d.xpos[frame["body"]] + R @ frame["center_local"], R @ frame[
        "normal_local"
    ]

