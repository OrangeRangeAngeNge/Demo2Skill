"""Input: tracked plan + calibrated cameras. Output: world-space HaWoR draft and minimal physical contract checks."""
from pathlib import Path
import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Slerp, Rotation
from ego2skill.tools.io import pose, read, scene
from ego2skill.tools.hand import hand_nodes, _node_spec
from ego2skill.tools.motion import tracked, rotation, quaternion, sample
from ego2skill.tools.physics import validate
from ego2skill.tools.contracts import binding, state_key, phases, events


def _best_ray_scale(nodes_cam, cam_by_id, frame_ids, target_pos):
    best_s, best_cost = 1.0, 1e9
    for sc in np.linspace(0.55, 1.15, 61):
        costs = []
        for fi in frame_ids:
            T = cam_by_id.get(int(fi))
            if T is None:
                continue
            pts_w = ((nodes_cam[int(fi)] * sc) @ T[:3, :3].T) + T[:3, 3]
            tips = pts_w[[4, 8, 12, 16, 20]].mean(axis=0)
            below = max(0.0, 0.012 - float(pts_w[:, 2].min())) * 4.0
            costs.append(float(np.linalg.norm(tips - target_pos)) + below)
        if costs:
            c = float(np.mean(costs))
            if c < best_cost:
                best_cost, best_s = c, float(sc)
    return best_s


def _hawor_world_curve(s, context, side, event, interval, cam_by_id):
    """Project HaWoR 21-node camera tracks into world space via calibrated cameras and fit smooth Sharpa IK."""
    with np.load(event["hand_track"], allow_pickle=False) as z:
        if "nodes_camera" not in z:
            return None
        nodes_cam = np.asarray(z["nodes_camera"], float)
        presence = np.asarray(z.get("presence", np.ones(len(nodes_cam), bool)), bool)
    start, end = float(interval[0]), float(interval[1])
    fps = float(context.get("fps", 30.0))
    f_start = max(0, min(len(nodes_cam) - 1, int(round(start * fps))))
    f_end = max(f_start, min(len(nodes_cam) - 1, int(round(end * fps))))
    sample_frames = sorted(set(list(range(f_start, f_end + 1, 3)) + [f_start, f_end]))
    if len(sample_frames) < 2 or not all(presence[fi] and int(fi) in cam_by_id for fi in sample_frames):
        return None
    times = np.array([fi / fps for fi in sample_frames], float)
    times[0], times[-1] = start, end

    # Anchor ray-preserving scalar depth scale on this hand's first target object & grasp window
    d_scale = 1.0
    if event.get("object"):
        try:
            target_pos = s.d.xpos[s.m.body(event["object"]).id].copy()
            g_t = float(event.get("grasp", start))
            g0 = max(f_start, min(f_end, int(round(g_t * fps))))
            g1 = max(g0, min(f_end, int(round((g_t + 0.4) * fps))))
            acq = [fi for fi in range(g0, g1 + 1) if presence[fi] and fi in cam_by_id]
            if acq:
                d_scale = _best_ray_scale(nodes_cam, cam_by_id, acq, target_pos)
        except KeyError:
            pass

    nodes_w = []
    for fi in sample_frames:
        T = cam_by_id[int(fi)]
        pts = ((nodes_cam[int(fi)] * d_scale) @ T[:3, :3].T) + T[:3, 3]
        min_z = float(pts[:, 2].min())
        if min_z < 0.012:
            pts = pts.copy()
            pts[:, 2] += (0.012 - min_z)
        nodes_w.append(pts)
    nodes_w = np.asarray(nodes_w)

    h = s.hand(side)
    _node_spec(s, side)
    cur_p = s.d.qpos[h["root_qa"]:h["root_qa"] + 7].copy()
    cur_q = np.clip(s.d.qpos[h["qa"]], *h["bounds"].T)
    bounds_lo = np.r_[[-np.inf] * 6, h["bounds"][:, 0]]
    bounds_hi = np.r_[[np.inf] * 6, h["bounds"][:, 1]]
    w = np.ones((21, 1)); w[[0, 4, 8, 12, 16, 20]] = 1.6
    init_pos = cur_p[:3] if context.get("continuation") else nodes_w[0, 0]
    prev_x = np.r_[init_pos, rotation(cur_p[3:]).as_rotvec(), cur_q]
    saved_qpos = s.d.qpos.copy()
    poses, joints, rmses = [], [], []
    try:
        for pts_w in nodes_w:
            def residual(x):
                s.d.qpos[h["root_qa"]:h["root_qa"] + 3] = x[:3]
                s.d.qpos[h["root_qa"] + 3:h["root_qa"] + 7] = quaternion(Rotation.from_rotvec(x[3:6]))
                s.d.qpos[h["qa"]] = x[6:]
                mujoco.mj_kinematics(s.m, s.d)
                pts = hand_nodes(s, side)
                return np.r_[((pts - pts_w) * w).ravel(), 0.15 * (x[:3] - prev_x[:3]),
                             0.04 * (x[3:6] - prev_x[3:6]), 0.008 * (x[6:] - prev_x[6:]), 0.002 * (x[6:] - cur_q)]
            res = least_squares(residual, prev_x, bounds=(bounds_lo, bounds_hi), max_nfev=60, xtol=1e-4, ftol=1e-4)
            prev_x = res.x.copy()
            p = np.r_[prev_x[:3], quaternion(Rotation.from_rotvec(prev_x[3:6]))]
            q = np.clip(prev_x[6:], h["bounds"][:, 0], h["bounds"][:, 1])
            s.d.qpos[h["root_qa"]:h["root_qa"] + 3] = p[:3]
            s.d.qpos[h["root_qa"] + 3:h["root_qa"] + 7] = p[3:]
            s.d.qpos[h["qa"]] = q
            mujoco.mj_kinematics(s.m, s.d)
            rmses.append(float(np.sqrt(np.mean((hand_nodes(s, side) - pts_w) ** 2))))
            poses.append(p); joints.append(q)
    finally:
        s.d.qpos[:] = saved_qpos
        mujoco.mj_forward(s.m, s.d)

    poses = np.asarray(poses); joints = np.asarray(joints)
    if context.get("continuation"):
        blend_dur = min(0.25, max(0.05, (end - start) * 0.15))
        for idx, t in enumerate(times):
            if t <= start + blend_dur:
                u = float(np.clip((t - start) / blend_dur, 0.0, 1.0))
                wb = u * u * (3.0 - 2.0 * u)
                poses[idx, :3] = (1.0 - wb) * cur_p[:3] + wb * poses[idx, :3]
                poses[idx, 3:] = quaternion(Slerp([0.0, 1.0], Rotation.concatenate([rotation(cur_p[3:]), rotation(poses[idx, 3:])]))(wb))
                joints[idx] = (1.0 - wb) * cur_q + wb * joints[idx]
        poses[0], joints[0] = cur_p, cur_q

    hand_dict = dict(time=times.tolist(), poses=poses.tolist(), joints=joints.tolist(), joint_names=h["names"], **binding(event))
    vis = dict(source="hawor_world_ik", ray_depth_scale=round(d_scale, 4), mean_node_rmse_m=round(float(np.mean(rmses)), 5))
    return hand_dict, vis, dict(time=times, wrist_pos=poses[:, :3], wrist_quat=poses[:, 3:], nodes_world=nodes_w)


def _curve(s, context, side, event, interval, hand=None):
    start, end = interval
    h = s.hand(side)
    current = s.d.qpos[h["root_qa"]:h["root_qa"] + 7].copy()
    neutral = np.clip(s.d.qpos[h["qa"]], *h["bounds"].T)
    if hand is not None and (binding(hand) != binding(event) or hand.get("state_key") != state_key(context)):
        raise ValueError("Selected grasp belongs to another object, acquisition or state")
    if event.get("object"):
        hand = dict(hand or dict(entry_pose=current, grasp_pose=current, open_joints=neutral, closed_joints=neutral))
        g, r = event["grasp"], event["release"]
        if event.get("initially_held"):
            hand.update(grasp_pose=current, closed_joints=neutral)
    else:
        g, r = start, end
    times = np.unique(np.r_[np.linspace(start, end, max(2, int((end - start) * 10) + 1)), g, r])
    if not event.get("object") and "track" not in event:
        poses = np.repeat(current[None], len(times), axis=0)
        visibility = dict(source="inactive_hand_initial_state")
    else:
        anchor = hand["grasp_pose"] if hand else current
        poses, visibility = tracked(event["track"], times, g, anchor, event["mapping"])
    if "release_pose" in event:
        release = np.flatnonzero(times == r)[0]
        desired = pose(event["release_pose"])
        correction = rotation(desired[3:]) * rotation(poses[release, 3:]).inv()
        weight = np.clip((times - g) / (r - g), 0, 1)
        poses[:, :3] += weight[:, None] * (desired[:3] - poses[release, :3])
        poses[:, 3:] = quaternion(Slerp([0, 1], Rotation.concatenate([Rotation.identity(), correction]))(weight) * rotation(poses[:, 3:]))
    if hand:
        entry = max(start, g - min(.3, (g - start) / 2))
        knots = np.unique(np.r_[times, entry])
        poses = sample(times, poses, knots)
        times = knots
        if not event.get("initially_held"):
            poses[np.flatnonzero(times == entry)[0]] = hand["entry_pose"]
        poses[np.flatnonzero(times == g)[0]] = hand["grasp_pose"]
        weight = np.clip((times - entry) / max(g - entry, 1e-9), 0, 1)
        if event.get("initially_held"):
            weight[:] = 1
        if r < end:
            weight *= 1 - np.clip((times - r) / min(.3, end - r), 0, 1)
        joints = (1 - weight[:, None]) * np.asarray(hand["open_joints"]) + weight[:, None] * np.asarray(hand["closed_joints"])
    else:
        joints = np.repeat(neutral[None], len(times), axis=0)
    if context.get("continuation"):
        poses[0], joints[0] = current, neutral
    elif "start_pose" in event:
        poses[0] = event["start_pose"]
    if "end_pose" in event:
        poses[-1] = event["end_pose"]
    return dict(time=times.tolist(), poses=poses.tolist(), joints=joints.tolist(), joint_names=h["names"], **binding(event)), visibility


def compile(context, plan, grasps=None, *, ref_output=None):
    """Build world-space HaWoR IK draft when calibrated cameras + hand_track exist; fallback cleanly otherwise."""
    state_key(context)
    if grasps is not None and set(grasps) != {key for _, key, e in events(plan) if e.get("object")}:
        raise ValueError("Selected grasps do not match planned acquisitions")
    s = scene(context)
    start, end = plan["interval"]
    cam_by_id = {}
    if grasps is None and context.get("camera_poses") and Path(context["camera_poses"]).is_file():
        raw = read(context["camera_poses"])
        rows = raw.get("frames", []) if isinstance(raw, dict) else raw
        cam_by_id = {int(r.get("frame", r.get("frame_id"))): np.asarray(r["camera_to_world"], float)
                     for r in rows if "camera_to_world" in r}
    hands, visibility, ref_dump = {}, {}, {}
    for side, value in plan["hands"].items():
        sequence = phases(value)
        pieces, seen = [], {}
        if grasps is None:
            event = next((e for e in sequence if e.get("object")), sequence[0])
            built = None
            if cam_by_id and event.get("hand_track") and Path(event["hand_track"]).is_file():
                built = _hawor_world_curve(s, context, side, event, [start, end], cam_by_id)
            if built is not None:
                hand, evidence, ref = built
                ref_dump["time"] = ref["time"]
                ref_dump[f"{side}_wrist_pos"] = ref["wrist_pos"]
                ref_dump[f"{side}_wrist_quat"] = ref["wrist_quat"]
                ref_dump[f"{side}_nodes_world"] = ref["nodes_world"]
            else:
                hand, evidence = _curve(s, context, side, event, [start, end])
            pieces.append(hand)
            seen = {e.get("grasp_id"): evidence for e in sequence}
        for i, event in enumerate(sequence if grasps is not None else []):
            key = (event.get("grasp_id") or f"{side}:{i}") if isinstance(value, list) else side
            lo = start if i == 0 else (sequence[i - 1]["release"] + event["grasp"]) / 2
            hi = end if i == len(sequence) - 1 else (event["release"] + sequence[i + 1]["grasp"]) / 2
            initial = dict(context, continuation=context.get("continuation", False) and i == 0)
            proposal = grasps[key]["hand"] if grasps is not None and event.get("object") else None
            hand, seen[key] = _curve(s, initial, side, event, [lo, hi], proposal)
            if pieces:
                hand["poses"][0] = pieces[-1]["poses"][-1]
                hand["joints"][0] = pieces[-1]["joints"][-1]
            pieces.append(hand)
        combined = dict(pieces[0])
        for field in ("time", "poses", "joints"):
            combined[field] = pieces[0][field] + [v for part in pieces[1:] for v in part[field][1:]]
        if isinstance(value, list):
            combined.pop("object", None)
            combined.pop("grasp_id", None)
        combined["phases"] = [{k: e[k] for k in ("object", "grasp_id", "contact_mode", "grasp", "release", "initially_held", "goals", "description") if k in e}
                              for e in sequence if e.get("object")]
        hands[side] = combined
        visibility[side] = seen if isinstance(value, list) else next(iter(seen.values()))
    if ref_output and ref_dump:
        ref_path = Path(ref_output)
        ref_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(ref_path, **ref_dump)
    return dict(
        interval=[start, end], hands=hands,
        objects=list(dict.fromkeys(e["object"] for _, _, e in events(plan) if e.get("object"))),
        goals=plan.get("goals", []), constraints=plan.get("constraints", []),
        intent_criteria=plan.get("intent_criteria", []), visibility=visibility,
    )


def contract(context, program, draft):
    """Minimal physical & anti-cheat contract: valid commands, intact goals/criteria, and exact continuation start."""
    validate(scene(context), program)
    for key in ("goals", "intent_criteria"):
        if program.get(key, []) != draft.get(key, []):
            raise ValueError(f"Trajectory changed frozen {key}")
    if set(program["hands"]) != set(draft["hands"]):
        raise ValueError("Trajectory changed participating hands")
    for side, old in draft["hands"].items():
        current = program["hands"][side]
        old_phases = old.get("phases", [])
        cur_phases = current.get("phases", [])
        if old_phases:
            old_id = [(e.get("object"), e.get("grasp_id")) for e in old_phases]
            cur_id = [(e.get("object"), e.get("grasp_id")) for e in cur_phases]
            if cur_id != old_id:
                raise ValueError("Trajectory changed phase identity")
            if [e.get("goals", []) for e in cur_phases] != [e.get("goals", []) for e in old_phases]:
                raise ValueError("Trajectory changed frozen phase goals")
        if context.get("continuation"):
            t, previous = program["interval"][0], draft["interval"][0]
            if not np.allclose(sample(current["time"], current["poses"], t), sample(old["time"], old["poses"], previous), atol=1e-4):
                raise ValueError("Trajectory changed actual initial hand pose")
            q = lambda h, at: [np.interp(at, h["time"], col) for col in np.asarray(h["joints"]).T]
            if not np.allclose(q(current, t), q(old, previous), atol=1e-4):
                raise ValueError("Trajectory changed actual initial joints")
    return program
