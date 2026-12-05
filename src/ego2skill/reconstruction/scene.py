"""Video-proposed rigid/hinged scene graphs, independent of task executors.

All dimensions/mechanics are explicitly uncertain priors. No action or task
success is inferred from MJCF compilation or passive settling.
"""

import copy
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares

from ego2skill.dataset import dump, inspect


def vector(value, n, label):
    a = np.asarray(value, dtype=float)
    if a.shape != (n,) or not np.isfinite(a).all():
        raise ValueError(f"Invalid {label}: expected {n} finite values")
    return a


def scalar(value, lo, hi, label):
    a = float(value)
    if not np.isfinite(a) or not lo <= a <= hi:
        raise ValueError(f"Invalid {label}: expected [{lo}, {hi}]")
    return a


def quaternion(value):
    q = vector(value, 4, "quaternion")
    if np.linalg.norm(q) < 1e-8:
        raise ValueError("Zero quaternion")
    return (q / np.linalg.norm(q)).tolist()


def validate(scene):
    s = copy.deepcopy(scene)
    from .hand_support import supports
    supports(s)
    if s.get("schema_version") != 1:
        raise ValueError("Expected general scene schema v1")
    if not isinstance(s.get("unsupported"), list) or not isinstance(
        s.get("uncertainties"), list
    ):
        raise ValueError("Explicit unsupported/uncertainties lists required")
    if not 1 <= len(s["bodies"]) <= 32:
        raise ValueError("Expected 1..32 bodies")
    names = set()
    for b in s["bodies"]:
        name = b["name"]
        if (
            not isinstance(name, str)
            or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", name)
            or name in names
        ):
            raise ValueError("Unique safe body name required")
        parent = b["parent"]
        if parent is not None and parent not in names:
            raise ValueError("Missing parent, cycle, or non-parent-first order")
        names.add(name)
        motion = b["motion"]
        if motion not in (["free", "fixed"] if parent is None else ["fixed", "hinge", "slide"]):
            raise ValueError("Roots: free/fixed; children: fixed/hinge/slide")
        vector(b["pos_m"], 3, "body position")
        b["quat_wxyz"] = quaternion(b["quat_wxyz"])
        j = b.get("joint")
        if (motion in ("hinge", "slide")) != (j is not None):
            raise ValueError("Hinge/slide requires joint; other bodies must not have joint")
        if j:
            if motion == 'hinge':
                from .joints import DEFAULT_HINGE_DAMPING_NMS_RAD
                j.setdefault('damping_Nms_rad', DEFAULT_HINGE_DAMPING_NMS_RAD)
            axis = vector(j["axis"], 3, "axis")
            if np.linalg.norm(axis) < 1e-8:
                raise ValueError("Zero hinge axis")
            j["axis"] = (axis / np.linalg.norm(axis)).tolist()
            vector(j["anchor_m"], 3, "anchor")
            from .joints import fields
            range_key, initial_key, stiffness_key, damping_key, spring_key = fields(motion)
            lo, hi = vector(j[range_key], 2, "range")
            if not lo < hi:
                raise ValueError("Invalid hinge range")
            scalar(j[initial_key], lo, hi, "initial joint position")
            scalar(j[stiffness_key], 0, 100, "stiffness")
            scalar(j[damping_key], 0, 10, "damping")
            scalar(j[spring_key], -100, 100, "spring reference")
            scalar(j.get("frictionloss", 0), 0, 100, "joint frictionloss")
        if not 1 <= len(b["geoms"]) <= 512:
            raise ValueError("Expected 1..512 collision components per body")
        for g in b["geoms"]:
            dims = {"box": 3, "sphere": 1, "cylinder": 2, "capsule": 2}
            if g['type']=='mesh':
                if not isinstance(g.get('mesh_file'),str) or not g['mesh_file'].strip() or not Path(g['mesh_file']).is_file():raise ValueError('Missing authored mesh file')
            else:
                if g["type"] not in dims:raise ValueError("Unsupported geometry")
                size = vector(g["size_m"], dims[g["type"]], "primitive size")
                if (size <= 0).any() or (size > 10).any():raise ValueError("Invalid primitive size")
            for key in ("contype", "conaffinity"):
                value = g.get(key, 1)
                if type(value) is not int or not 0 <= value <= 32767:
                    raise ValueError("Invalid collision mask: " + key)
            vector(g["pos_m"], 3, "geom position")
            g["quat_wxyz"] = quaternion(g["quat_wxyz"])
            scalar(g["mass_kg"], 1e-7, 1000, "mass")
            rgba = vector(g["rgba"], 4, "color")
            friction = vector(g["friction"], 3, "friction")
            if (
                (rgba < 0).any()
                or (rgba > 1).any()
                or (friction < 0).any()
                or (friction > 10).any()
            ):
                raise ValueError("Invalid material")
    c = s["camera"]
    pos = vector(c["position_m"], 3, "camera position")
    look = vector(c["look_at_m"], 3, "camera look-at")
    up = vector(c["up"], 3, "camera up")
    if (
        np.linalg.norm(pos - look) < 1e-5
        or np.linalg.norm(np.cross(pos - look, up)) < 1e-6
    ):
        raise ValueError("Degenerate camera basis")
    scalar(c["fovy_deg"], 10, 140, "camera field of view")
    for p in s.get("landmarks", []):
        if p["body"] not in names:
            raise ValueError("Unknown landmark body")
        vector(p["point_local_m"], 3, "landmark point")
        vector(p["pixel"], 2, "landmark pixel")
    return s


def nums(a):
    return " ".join(str(float(x)) for x in a)


def camera_axes(c):
    z = np.asarray(c["position_m"]) - c["look_at_m"]
    z = z / np.linalg.norm(z)
    x = np.cross(c["up"], z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.column_stack([x, y, z])


def build(scene, run):
    s = validate(scene)
    root = ET.Element("mujoco", model="general rigid and passive hinge reconstruction")
    ET.SubElement(root, "compiler", angle="radian", autolimits="true")
    phys = s.get("simulation_physics") or {}
    opt_attrs = dict(timestep="0.001", gravity="0 0 -9.81", integrator="implicitfast")
    for k, v in (phys.get("option") or {}).items():
        opt_attrs[str(k)] = str(v)
    option_node = ET.SubElement(root, "option", **opt_attrs)
    flag_attrs = {str(k): str(v) for k, v in (phys.get("option_flag") or {}).items()}
    backend=s.get("collision_backend","native")
    if backend not in ("native","legacy"):raise ValueError("Unknown collision backend")
    if backend=="legacy":flag_attrs["nativeccd"]="disable"
    if flag_attrs:ET.SubElement(option_node,"flag",**flag_attrs)
    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "global", offwidth="1280", offheight="1280")
    world = ET.SubElement(root, "worldbody")
    ET.SubElement(world, "light", pos="0 -1 3", dir="0 0 -1", diffuse=".8 .8 .8")
    c = s["camera"]
    axes = camera_axes(c)
    camera_node=ET.SubElement(
        world,
        "camera",
        name="ego",
        pos=nums(c["position_m"]),
        xyaxes=nums(np.r_[axes[:, 0], axes[:, 1]]),
        fovy=str(c["fovy_deg"]),
    )
    if c.get('intrinsics'):
        k=c['intrinsics'];camera_node.attrib.pop('fovy',None)
        camera_node.set('resolution',f"{k['width']} {k['height']}")
        camera_node.set('sensorsize',nums([k['width']*.0001,k['height']*.0001]))
        camera_node.set('focalpixel',nums([k['fx'],k['fy']]))
        camera_node.set('principalpixel',nums([k['width']/2-k['cx'],k['height']/2-k['cy']]))
    assets=ET.SubElement(root,"asset")
    nodes = {}
    for b in s["bodies"]:
        node = ET.SubElement(
            world if b["parent"] is None else nodes[b["parent"]],
            "body",
            name=b["name"],
            pos=nums(b["pos_m"]),
            quat=nums(b["quat_wxyz"]),
        )
        nodes[b["name"]] = node
        if b["motion"] == "free":
            ET.SubElement(node, "freejoint", name=b["name"] + "_free")
        if b["motion"] in ("hinge", "slide"):
            j = b["joint"]
            from .joints import fields
            rk, ik, sk, dk, refk = fields(b["motion"])
            ET.SubElement(
                node,
                "joint",
                name=b["name"] + "_" + b["motion"],
                type=b["motion"],
                axis=nums(j["axis"]),
                pos=nums(j["anchor_m"]),
                range=nums(j[rk]),
                stiffness=str(j[sk]),
                damping=str(j[dk]),
                springref=str(j[refk]),
                armature="0.000001",
                frictionloss=str(j.get("frictionloss", 0)),
                solimpfriction=".999 .999 .001",
            )
        for i, g in enumerate(b["geoms"]):
            size = np.array(g.get("size_m",[]), float)
            if g["type"] == "box":
                size /= 2
            elif g["type"] in ("cylinder", "capsule"):
                size[1] /= 2
            mesh=g.get('mesh_file',g.get('blender_mesh'))
            mesh_name=f"blender_{b['name']}_{i}"
            if mesh:ET.SubElement(assets,"mesh",name=mesh_name,file=str(Path(mesh).resolve()))
            attributes=dict(type="mesh",mesh=mesh_name) if mesh else dict(type=g['type'],size=nums(size))
            g_phys = dict(phys.get("default_geom") or {})
            g_phys.update((phys.get("body_geoms") or {}).get(b["name"], {}).get(str(i), {}))
            for pk in ("condim", "solref", "solimp", "margin", "gap", "priority", "solmix"):
                if pk in g and g[pk] is not None:
                    g_phys[pk] = str(g[pk])
            extra_contact = {
                pk: str(g_phys[pk])
                for pk in ("solimp", "margin", "gap", "priority", "solmix")
                if pk in g_phys
            }
            ET.SubElement(
                node,
                "geom",
                name=f"{b['name']}_geom_{i}",
                **attributes,
                pos=nums(g["pos_m"]),
                quat=nums(g["quat_wxyz"]),
                mass=str(g["mass_kg"]),
                rgba=nums(g["rgba"]),
                friction=nums(g["friction"]),
                condim=str(g_phys.get("condim", "4")),
                contype=str(g.get("contype", 1)),
                conaffinity=str(g.get("conaffinity", 1)),
                solref=str(g_phys.get("solref", ".006 1")),
                **extra_contact,
            )
    for b in s['bodies']:
        if not b.get('visual_meshes'):continue
        # Physical components remain available for collision/FK but are not drawn.
        for g in nodes[b['name']].findall('geom'):g.set('rgba','0 0 0 0')
        for i,g in enumerate(b['visual_meshes']):
            name=f"visual_{b['name']}_{i}"
            ET.SubElement(assets,'mesh',name=name,file=str(Path(g['mesh_file']).resolve()),inertia='shell')
            appearance={}
            if g.get('texture_file'):
                ET.SubElement(assets,'texture',name=name+'_tex',type='2d',file=str(Path(g['texture_file']).resolve()))
                ET.SubElement(assets,'material',name=name+'_mat',texture=name+'_tex',texuniform='false')
                appearance['material']=name+'_mat'
            ET.SubElement(nodes[b['name']],'geom',**appearance,name=name,type='mesh',mesh=name,
                pos=nums(g['pos_m']),quat=nums(g['quat_wxyz']),rgba=nums(g['rgba']),
                mass='0',contype='0',conaffinity='0',group='2')
    run = Path(run)
    run.mkdir(parents=True, exist_ok=True)
    path = run / "scene.xml"
    ET.ElementTree(root).write(path, encoding="unicode")
    m = mujoco.MjModel.from_xml_path(str(path))
    d = mujoco.MjData(m)
    for b in s["bodies"]:
        if b["motion"] in ("hinge", "slide"):
            from .joints import fields, name
            d.qpos[m.joint(name(b)).qposadr[0]] = b["joint"][fields(b["motion"])[1]]
    mujoco.mj_forward(m, d)
    np.savez_compressed(run / "initial_state.npz", qpos=d.qpos, qvel=d.qvel)
    return m, d


def resolve_initial_contacts(scene, m, d, run):
    """Bounded root translation fit; never changes topology or dynamic motion."""
    from itertools import combinations

    from .hand_support import held_bodies
    held = held_bodies(scene)
    roots = [b for b in scene["bodies"] if b["motion"] == "free" and b["name"] not in held]
    before = max([0.0] + [-float(c.dist) for c in d.contact])
    report = dict(
        applied=False, before_max_penetration_m=before, translation_limit_m=0.03
    )
    if not roots or before < 0.0005:
        dump(Path(run) / "initial_contact_fit.json", report)
        return scene
    qas = [int(m.joint(b["name"] + "_free").qposadr[0]) for b in roots]
    base = d.qpos.copy()
    owner = {}
    for i in range(1, m.nbody):
        parent = i
        while m.body_parentid[parent] != 0:
            parent = int(m.body_parentid[parent])
        owner[i] = parent
    free_bids = {m.body(b["name"]).id for b in roots}
    pairs = [
        (a, b)
        for a, b in combinations(range(m.ngeom), 2)
        if owner[int(m.geom_bodyid[a])] != owner[int(m.geom_bodyid[b])]
        and (
            owner[int(m.geom_bodyid[a])] in free_bids
            or owner[int(m.geom_bodyid[b])] in free_bids
        )
    ]

    def residual(x):
        d.qpos[:] = base
        for i, qa in enumerate(qas):
            d.qpos[qa : qa + 3] += x[i * 3 : i * 3 + 3]
        mujoco.mj_forward(m, d)
        gaps = [
            min(mujoco.mj_geomDistance(m, d, a, b, 0.001, None) - 0.0001, 0) * 1000
            for a, b in pairs
        ]
        return np.r_[gaps, x * 2]

    fit = least_squares(
        residual,
        np.zeros(len(roots) * 3),
        bounds=(-0.03, 0.03),
        max_nfev=80,
        diff_step=1e-4,
    )
    residual(fit.x)
    after = max([0.0] + [-float(c.dist) for c in d.contact])
    if after < before:
        scene = copy.deepcopy(scene)
        byname = {b["name"]: b for b in scene["bodies"]}
        for i, b in enumerate(roots):
            byname[b["name"]]["pos_m"] = (
                np.array(b["pos_m"]) + fit.x[i * 3 : i * 3 + 3]
            ).tolist()
        report["applied"] = True
    report.update(
        after_max_penetration_m=after,
        translations_m={
            b["name"]: fit.x[i * 3 : i * 3 + 3].tolist() for i, b in enumerate(roots)
        },
    )
    dump(Path(run) / "initial_contact_fit.json", report)
    d.qpos[:] = base
    mujoco.mj_forward(m, d)
    return scene


def fit_camera(scene, m, d, info, run):
    """Fit camera only to model-estimated 2D correspondences; scale stays a prior."""
    landmarks = scene.get("landmarks", [])
    report = dict(
        applied=False,
        correspondence_source="video-model estimates, not independent measured ground truth",
    )
    if len(landmarks) < 6:
        report["reason"] = "fewer than six landmarks"
        dump(Path(run) / "camera_fit.json", report)
        return scene
    world = []
    for p in landmarks:
        bid = m.body(p["body"]).id
        world.append(d.xpos[bid] + d.xmat[bid].reshape(3, 3) @ p["point_local_m"])
    world = np.array(world)
    pixels = np.array([p["pixel"] for p in landmarks])
    if np.linalg.matrix_rank(world - world.mean(0), tol=1e-6) < 2:
        report["reason"] = "collinear landmarks"
        dump(Path(run) / "camera_fit.json", report)
        return scene
    c = scene["camera"]
    axes = camera_axes(c)
    f = info["height"] / 2 / np.tan(np.deg2rad(c["fovy_deg"]) / 2)
    x0 = np.r_[c["position_m"], Rotation.from_matrix(axes).as_rotvec(), np.log(f)]
    diagonal = np.hypot(info["width"], info["height"])

    def project(x):
        v = (world - x[:3]) @ Rotation.from_rotvec(x[3:6]).as_matrix()
        depth = -v[:, 2]
        xy = v[:, :2] / np.maximum(depth[:, None], 1e-4) * np.exp(x[6])
        return xy * [1, -1] + [info["width"] / 2, info["height"] / 2], depth

    def residual(x):
        pred, depth = project(x)
        return np.r_[
            (pred - pixels).ravel() / diagonal,
            np.minimum(depth - 0.001, 0) * 10,
            (x - x0) * 0.005,
        ]

    lower = np.r_[
        x0[:3] - 2,
        x0[3:6] - np.pi,
        np.log(info["height"] / 2 / np.tan(np.deg2rad(140) / 2)),
    ]
    upper = np.r_[
        x0[:3] + 2,
        x0[3:6] + np.pi,
        np.log(info["height"] / 2 / np.tan(np.deg2rad(10) / 2)),
    ]
    fit = least_squares(
        residual, x0, bounds=(lower, upper), loss="soft_l1", f_scale=0.02, max_nfev=250
    )
    before, _ = project(x0)
    after, depth = project(fit.x)
    old = float(np.mean(np.linalg.norm(before - pixels, axis=1)))
    new = float(np.mean(np.linalg.norm(after - pixels, axis=1)))
    if np.all(depth > 0.001) and new < old:
        scene = copy.deepcopy(scene)
        r = Rotation.from_rotvec(fit.x[3:6]).as_matrix()
        pos = fit.x[:3]
        scene["camera"] = dict(
            position_m=pos.tolist(),
            look_at_m=(pos - r[:, 2]).tolist(),
            up=r[:, 1].tolist(),
            fovy_deg=float(
                np.rad2deg(2 * np.arctan(info["height"] / 2 / np.exp(fit.x[6])))
            ),
        )
        report["applied"] = True
    report.update(
        before_mean_error_px=old,
        after_mean_error_px=new,
        original_camera=c,
        final_camera=scene["camera"],
    )
    dump(Path(run) / "camera_fit.json", report)
    return scene


def audit(scene, m, d, info, run, render=True):
    """Probe passive physics, not action execution. Never alters saved initial pose."""
    run = Path(run)
    from .hand_support import PassiveStep
    passive_step = PassiveStep(m, d, scene)
    initial_qpos = d.qpos.copy()
    initial_pos = d.xpos.copy()
    initial_pen = max([0.0] + [-float(c.dist) for c in d.contact])
    points = []
    errors = []
    cam = m.camera("ego").id
    R = d.cam_xmat[cam].reshape(3, 3)
    position = d.cam_xpos[cam]
    focal = info["height"] / 2 / np.tan(np.deg2rad(scene["camera"]["fovy_deg"]) / 2)
    for p in scene.get("landmarks", []):
        bid = m.body(p["body"]).id
        w = d.xpos[bid] + d.xmat[bid].reshape(3, 3) @ p["point_local_m"]
        v = R.T @ (w - position)
        pixel = None
        if v[2] < -1e-6:
            pixel = [
                scene["camera"].get("intrinsics",{}).get("cx",info["width"]/2) + scene["camera"].get("intrinsics",{}).get("fx",focal)*v[0]/-v[2],
                scene["camera"].get("intrinsics",{}).get("cy",info["height"]/2) - scene["camera"].get("intrinsics",{}).get("fy",focal)*v[1]/-v[2],
            ]
            errors.append(float(np.linalg.norm(np.array(pixel) - p["pixel"])))
        points.append(dict(**p, projected_pixel=pixel))
    dump(run / "landmark_projection.json", points)
    if render:
        scale = min(1, 960 / max(info["width"], info["height"]))
        width = max(2, int(info["width"] * scale) // 2 * 2)
        height = max(2, int(info["height"] * scale) // 2 * 2)
        renderer = mujoco.Renderer(m, height=height, width=width)
        renderer.update_scene(d, camera="ego")
        rgb = renderer.render()
        cv2.imwrite(
            str(run / "reconstruction.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        )
        first = cv2.imread(info["keyframes"][0]["file"])
        first = cv2.resize(first, (width, height))
        comparison = np.hstack([first, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)])
        cv2.imwrite(str(run / "source_reconstruction.jpg"), comparison)
        renderer.close()
    qpos = [d.qpos.copy()]
    times = [0.0]
    max_displacement = 0.0
    for step in range(500):
        passive_step(m, d)
        max_displacement = max(
            max_displacement,
            float(np.max(np.linalg.norm(d.xpos - initial_pos, axis=1))),
        )
        if step % 10 == 9:
            qpos.append(d.qpos.copy())
            times.append(d.time)
    finite = bool(np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all())
    warnings = d.warning.number.tolist()
    np.savez_compressed(run / "passive_probe.npz", time=times, qpos=np.array(qpos))
    report = dict(
        compiled=True,
        finite_passive_probe=finite,
        passive_probe_seconds=0.5,
        initial_maximum_penetration_mm=1000 * initial_pen,
        maximum_body_displacement_m=max_displacement,
        warnings=warnings,
        object_actuators=int(m.nu),
        attachments=int(m.neq),
        landmark_count=len(points),
        visible_landmark_count=len(errors),
        mean_landmark_reprojection_error_px=float(np.mean(errors)) if errors else None,
        unsupported=scene["unsupported"],
        geometry_is_approximate=True,
        metric_scale_is_prior=True,
        camera_is_video_prior=True,
        task_success=False,
        action_trajectory_generated=False,
        deferred_hand_support=sorted(passive_step.names),
        passive_probe_note="Hand-supported assemblies retain observed poses in this reconstruction-only probe. Real support must be verified during trajectory execution.",
    )
    report["passive_scene_stable"] = bool(
        finite and not any(warnings) and max_displacement < 0.005
    )
    report["ready_for_planner_review"] = bool(
        finite
        and report["passive_scene_stable"]
        and not any(warnings)
        and initial_pen < 0.003
        and not scene["unsupported"]
        and len(errors) >= 6
        and len(errors) == len(points)
        and np.mean(errors) < 0.05 * np.hypot(info["width"], info["height"])
    )
    dump(run / "reconstruction_report.json", report)
    d.qpos[:] = initial_qpos
    d.qvel[:] = 0
    d.time = 0
    mujoco.mj_forward(m, d)
    return report

