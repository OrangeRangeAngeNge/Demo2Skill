"""21-node fitting and shared-world interaction diagnostics."""
from pathlib import Path
import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from ego2skill.tools.geometry import pad_frames, pad_state, FINGERS
from .io import array, pose, scene, write
from .motion import rotation, quaternion
from .physics import rollout
from .contracts import candidate


def validate(s, side, hand):
    h = s.hand(side)
    if hand["joint_names"] != h["names"]:
        raise ValueError("Hand joint order differs from scene")
    for key in ("entry_pose", "grasp_pose"):
        pose(hand[key])
    for key in ("open_joints", "closed_joints"):
        q = array(hand[key], (len(h["acts"]),), key)
        if np.any(q < h["bounds"][:, 0]) or np.any(q > h["bounds"][:, 1]):
            raise ValueError("Hand joints outside limits")
    return hand


def _node_spec(s, side):
    cache = getattr(s, "_hand_node_cache", None)
    if cache is None:
        cache = {}
        s._hand_node_cache = cache
    if side not in cache:
        h = s.hand(side)
        frames = pad_frames(s, side)
        groups = []
        for f in FINGERS:
            suffixes = (
                [f + "_CMC_FE", f + "_MCP_FE", f + "_IP"]
                if f == "thumb"
                else [f + "_MCP_FE", f + "_PIP", f + "_DIP"]
            )
            jids = [next(int(j) for j in h["joints"] if s.m.joint(j).name.endswith(sfx)) for sfx in suffixes]
            groups.append((jids, frames[f]))
        cache[side] = (h["root_qa"], groups)
    return cache[side]


def hand_nodes(s, side):
    """Same anatomical correspondence used for source nodes and rendered overlays (cached frames)."""
    root_qa, groups = _node_spec(s, side)
    points = [s.d.qpos[root_qa : root_qa + 3].copy()]
    for jids, frame in groups:
        for j in jids:
            points.append(s.d.xanchor[j].copy())
        points.append(pad_state(s, frame)[0].copy())
    return np.asarray(points)


def fit(context, side, nodes_world, output, seed=None):
    """Optional least-squares proposal using fast kinematics; agent reviews and may edit every joint."""
    s = scene(context); h = s.hand(side); target = array(nodes_world, (21, 3), "nodes_world")
    root = s.d.qpos[h["root_qa"]:h["root_qa"] + 7]
    p = pose(seed["pose"]) if seed else np.r_[target[0], root[3:]]
    q = np.asarray(seed["joints"]) if seed else np.clip(s.d.qpos[h["qa"]], *h["bounds"].T)
    initial = np.r_[p[:3], rotation(p[3:]).as_rotvec(), q]
    _node_spec(s, side)  # pre-populate cache

    def residual(x):
        s.d.qpos[h["root_qa"]:h["root_qa"] + 3] = x[:3]
        s.d.qpos[h["root_qa"] + 3:h["root_qa"] + 7] = quaternion(Rotation.from_rotvec(x[3:6]))
        s.d.qpos[h["qa"]] = x[6:]
        mujoco.mj_kinematics(s.m, s.d)
        return np.r_[(hand_nodes(s, side) - target).ravel(), .001 * (x[6:] - q)]

    result = least_squares(
        residual, initial,
        bounds=(np.r_[[-np.inf] * 6, h["bounds"][:, 0]], np.r_[[np.inf] * 6, h["bounds"][:, 1]]),
        max_nfev=150,
    )
    p = np.r_[result.x[:3], quaternion(Rotation.from_rotvec(result.x[3:6]))]
    hand = dict(
        entry_pose=p.tolist(), grasp_pose=p.tolist(), joint_names=h["names"],
        open_joints=q.tolist(), closed_joints=result.x[6:].tolist(),
        node_rmse_m=float(np.sqrt(np.mean(residual(result.x)[:63] ** 2))), physical_success=False,
    )
    write(output, hand)
    return hand


def evaluate(context, side, hand, output):
    s = scene(context); validate(s, side, hand)
    p = hand["grasp_pose"]; s.pose(side, p[:3], p[3:], hand["closed_joints"])
    out = Path(output); out.mkdir(parents=True, exist_ok=True)
    views = [s.render(out / f"view_{angle}.png", lookat=p[:3], distance=.35, azimuth=angle)
             for angle in (0, 90, 180, 270)]
    contacts = [dict(geom1=s.m.geom(c.geom1).name, geom2=s.m.geom(c.geom2).name, distance_m=float(c.dist))
                for c in s.d.contact]
    return dict(views=views, nodes_world=hand_nodes(s, side).tolist(), contacts=contacts, physical_success=False)


def interaction(event):
    mode = event.get("contact_mode")
    if mode not in ("hold", "stabilize", "contact"):
        raise ValueError("Declare contact_mode: hold, stabilize or contact")
    return mode


def measure(data, hi, oi, event):
    """Diagnostic contact & slip metrics over [grasp, release); never an arbitrary failure gate."""
    mode = interaction(event)
    t = data.get("program_time", data["source_time"]); active = (t >= event["grasp"]) & (t < event["release"])
    if not active.any():
        return dict(contact_mode=mode, contact_valid=False, slip_m=1e6, rotation_slip_rad=1e6,
                    contact_fraction=0., reason="No samples in interaction interval; lengthen this phase")
    obj = data["object_poses"][active, oi]; wrist = data["hand_poses"][active, hi]
    relative = rotation(wrist[:, 3:]).inv().apply(obj[:, :3] - wrist[:, :3])
    relative_r = rotation(wrist[:, 3:]).inv() * rotation(obj[:, 3:])
    slip = float(np.max(np.linalg.norm(relative - relative[0], axis=1)))
    angle = float(np.max((relative_r[0].inv() * relative_r).magnitude()))
    displacement = float(np.max(np.linalg.norm(obj[:, :3] - obj[0, :3], axis=1)))
    turn = float(np.max((rotation(obj[0, 3:]).inv() * rotation(obj[:, 3:])).magnitude()))
    contact = float(np.mean(data["contact_force"][active, hi, oi] > .01))
    passed = contact > 0
    if mode == "hold":
        passed = contact >= .8 and slip <= .02 and angle <= .5
    elif mode == "stabilize":
        passed = contact >= .8 and displacement <= .01 and turn <= .15
    return dict(contact_mode=mode, contact_valid=bool(passed), slip_m=slip,
                rotation_slip_rad=angle, displacement_m=displacement,
                rotation_magnitude_rad=turn, contact_fraction=contact)


def evaluate_program(program, output):
    from ego2skill.tools.acceptance import goal_checks
    from .io import read
    result = read(Path(output) / "result.json")
    with np.load(Path(output) / "trajectory.npz") as archive:
        data = {key: archive[key] for key in archive.files}
    reports = {}
    hands_list = list(data["hands"])
    objs_list = list(data["objects"])
    for side, hand in program["hands"].items():
        for event in hand.get("phases", []):
            interaction(event)
            if not result["simulation_complete"]:
                reports[event["grasp_id"]] = dict(passed=False, reason="Simulation incomplete")
                continue
            if side not in hands_list or event.get("object") not in objs_list:
                continue
            metrics = measure(data, hands_list.index(side), objs_list.index(event["object"]), event)
            checks = goal_checks(output, event.get("goals", []), event["release"])
            passed = result["physics_valid"] and metrics["contact_valid"] and all(c["passed"] for c in checks)
            reports[event["grasp_id"]] = dict(**metrics, goal_checks=checks, passed=bool(passed))
    write(Path(output) / "interaction_results.json", reports)
    return reports


def test_all(context, events, hands, output, plan=None):
    from ego2skill.execution.program import compile
    selected = {side: dict(hand=candidate(context, events[side], validate(scene(context), side, hand)))
                for side, hand in hands.items()}
    plan = plan or dict(interval=context.get("episode_interval", [0., max(e["release"] for e in events.values())]), hands=events)
    program = compile(context, plan, selected)
    result = rollout(context, program, output, initialize=not context.get("continuation", False))
    checks = evaluate_program(program, output)
    reports = {side: dict(result, **checks[events[side]["grasp_id"]], candidate=entry["hand"])
               for side, entry in selected.items()}
    write(Path(output) / "grasp_results.json", reports)
    return reports


def test(context, side, event, hand, output):
    return test_all(context, {side: event}, {side: hand}, output)[side]
