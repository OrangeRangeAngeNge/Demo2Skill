"""One native MuJoCo loop with prefix rollout, continuity guardrail, exact replay and generic diagnostics."""
from pathlib import Path
import numpy as np
import mujoco
from .io import array, pose, read, scene, write
from .motion import sample, rotation, speed_peaks, source_time as video_time
from .contracts import state_key
from .state import STATE_FIELDS, snapshot
from .contact import bodies as contact_bodies

MAX_LINEAR_JUMP_M_S = 6.0
MAX_ANGULAR_JUMP_RAD_S = 35.0


def validate(s, program):
    start, end = array(program["interval"], (2,), "interval")
    if end <= start or not program["hands"] or set(program["hands"]) - {"left", "right"}:
        raise ValueError("Need positive interval and left/right hands")
    speed = float(program.get("execution_speed", 1.0))
    if not np.isfinite(speed) or speed <= 0:
        raise ValueError("execution_speed must be positive")
    from ego2skill.common.runtime import operations
    for side, hand in program["hands"].items():
        h = s.hand(side); t = np.asarray(hand["time"], float)
        p = array(hand["poses"], (len(t), 7), "poses")
        sample(t, p, start)
        if t[0] > start + 1e-9 or t[-1] < end - 1e-9 or hand["joint_names"] != h["names"]:
            raise ValueError("Commands must cover interval and match joint order")
        q = array(hand["joints"], (len(t), len(h["acts"])), "joints")
        if np.any(q < h["bounds"][:, 0] - 1e-8) or np.any(q > h["bounds"][:, 1] + 1e-8):
            raise ValueError("Joint targets outside limits")
        if not program.get("allow_discontinuous_jumps", False):
            dt_arr = np.diff(t) / speed
            lin_v = np.linalg.norm(np.diff(p[:, :3], axis=0), axis=1) / dt_arr
            ang_v = (rotation(p[:-1, 3:]).inv() * rotation(p[1:, 3:])).magnitude() / dt_arr
            i_lin, i_ang = int(np.argmax(lin_v)), int(np.argmax(ang_v))
            if lin_v[i_lin] > MAX_LINEAR_JUMP_M_S:
                raise ValueError(f"{side} wrist teleport/jump {lin_v[i_lin]:.2f} m/s at t={t[i_lin]:.3f}->{t[i_lin+1]:.3f}s")
            if ang_v[i_ang] > MAX_ANGULAR_JUMP_RAD_S:
                raise ValueError(f"{side} wrist angular jump {ang_v[i_ang]:.2f} rad/s at t={t[i_ang]:.3f}->{t[i_ang+1]:.3f}s")
        for item in hand.get("operations", []):
            a, b = array(item["interval"], (2,), "operation interval")
            if not start <= a < b <= end:
                raise ValueError("Operation must have a positive interval covered by the executed commands")
            item["operation"] = operations.validate(s, side, item["operation"], item["object"])
    for name in program.get("objects", []):
        s.m.body(name)
    return program


def _non_hand_1dof_joints(s, hands):
    hand_j = set()
    for h in hands.values():
        hand_j.update(int(j) for j in h["joints"])
        rj = int(s.m.body_jntadr[h["root"]])
        if rj >= 0:
            hand_j.add(rj)
    out = []
    for ji in range(s.m.njnt):
        if ji not in hand_j and int(s.m.jnt_type[ji]) in (mujoco.mjtJoint.mjJNT_SLIDE, mujoco.mjtJoint.mjJNT_HINGE):
            out.append((s.m.joint(ji).name, int(s.m.jnt_qposadr[ji]), int(s.m.jnt_type[ji])))
    return out


def _hawor_similarity(context, program, prog_times, hand_poses_arr, hands_order):
    ref_path = context.get("hawor_world_ref")
    if not ref_path or not Path(ref_path).is_file():
        return {}
    ref = np.load(ref_path, allow_pickle=False)
    ref_t = ref["time"]
    out = {}
    for hi, side in enumerate(hands_order):
        key = f"{side}_wrist_pos"
        if key not in ref:
            continue
        src_t = video_time(context, program, prog_times)
        ref_pos = np.column_stack([np.interp(src_t, ref_t, ref[key][:, k]) for k in range(3)])
        diff = np.linalg.norm(hand_poses_arr[:, hi, :3] - ref_pos, axis=1)
        out[side] = dict(
            mean_wrist_dev_m=round(float(np.mean(diff)), 4),
            max_wrist_dev_m=round(float(np.max(diff)), 4),
            max_dev_at_t=round(float(prog_times[int(np.argmax(diff))]), 3),
        )
    return out


def rollout(context, program, output, *, initialize=False, speed=1., fps=30., end_time=None, charge_budget=True):
    """Execute fresh output; optional end_time runs a fast prefix rollout without altering physics."""
    if isinstance(program, (str, Path)):
        program = read(program)
    from .budget import charge
    if charge_budget:
        charge(context, "trials")
    initial_key = state_key(context)
    speed = float(program.get("execution_speed", speed))
    if not np.isfinite([speed, fps]).all() or min(speed, fps) <= 0:
        raise ValueError("speed and fps must be positive")
    out = Path(output).resolve(); out.mkdir(parents=True, exist_ok=False)
    s = scene(context); m, d = s.m, s.d
    program = validate(s, program); write(out / "program.json", program)
    speed_report = dict(speed_peaks(program), enforced=False, slowdown_factor=1. / speed)
    command_linear = command_angular = 0.
    hands = {side: s.hand(side) for side in program["hands"]}
    hands_order = list(hands)
    start, full_end = float(program["interval"][0]), float(program["interval"][1])
    end = full_end if end_time is None else min(full_end, float(end_time))
    if end <= start:
        raise ValueError("end_time must exceed interval start")
    dt = float(m.opt.timestep)
    if initialize:
        for side in (program["hands"] if initialize is True else initialize):
            hand = program["hands"][side]
            p = sample(hand["time"], hand["poses"], start)
            q = [np.interp(start, hand["time"], col) for col in np.asarray(hand["joints"]).T]
            s.pose(side, p[:3], p[3:], q)
            h = hands[side]; root_joint = m.body_jntadr[h["root"]]
            d.qvel[m.jnt_dofadr[root_joint]:m.jnt_dofadr[root_joint] + 6] = 0
            d.qvel[h["dofs"]] = 0
    if np.any(d.xfrc_applied) or np.any(d.qfrc_applied):
        raise ValueError("External applied forces are not supported")
    mujoco.mj_forward(m, d)
    mujoco.mj_saveModel(m, str(out / "scene.mjb"), None)
    objects = list(dict.fromkeys(program.get("objects", [])))
    ids = [m.body(name).id for name in objects]
    spec = mujoco.mjtState.mjSTATE_INTEGRATION
    state = np.empty(mujoco.mj_stateSize(m, spec))
    rows = {k: [] for k in ("state", "qpos", "qvel", "time", "program_time", "source_time", "object_poses", "hand_poses", "contact_force", "penetration")}
    controls = {k: [] for k in ("ctrl", "mocap_pos", "mocap_quat")}
    previous = {}; cache = {}; op_states = {}; op_reports = {}; controllers = {}
    from ego2skill.common.runtime import operations
    from ego2skill.skills.hand import GripController
    for side, hand in program["hands"].items():
        if "grip" in hand:
            controllers[(side, "grip")] = GripController(s, side, hand["grip"]["handle"])
        for gi, gitem in enumerate(hand.get("grips", [])):
            controllers[(side, "grips", gi)] = GripController(s, side, gitem["handle"])
        for j, item in enumerate(hand.get("operations", [])):
            if "handle" in item:
                controllers[(side, j)] = GripController(s, side, item["handle"])
            elif item["operation"]["type"] == "squeeze" and item["operation"].get("controller") != "surface_contact":
                raise ValueError("Jacobian squeeze needs an explicit GraspHandle")
    steps = int(np.ceil((end - start) / speed / dt)); origin = float(d.time)
    completed = True; warning_count = 0

    hand_bodies = [set(h["bodies"]) for h in hands.values()]
    object_bodies = [set(s.descendants(b)) for b in ids]
    scene_joints = _non_hand_1dof_joints(s, hands)
    joint_stats = {nm: dict(start=float(d.qpos[adr]), min=float(d.qpos[adr]), max=float(d.qpos[adr]), end=float(d.qpos[adr]), kind="slide" if jt == mujoco.mjtJoint.mjJNT_SLIDE else "hinge")
                   for nm, adr, jt in scene_joints}
    commands = {}; max_pen = 0.; max_pen_detail = None; pen_events = []; timeline = []

    def record(i):
        nonlocal max_pen, max_pen_detail
        mujoco.mj_forward(m, d)
        mujoco.mj_getState(m, d, state, spec)
        if not np.isfinite(state).all():
            raise FloatingPointError("Nonfinite native integration state")
        pt = min(end, start + i * dt * speed)
        st = video_time(context, program, pt)
        for key, value in [("state", state), ("qpos", d.qpos), ("qvel", d.qvel),
                           ("time", i * dt), ("program_time", pt), ("source_time", st),
                           ("object_poses", np.c_[d.xpos[ids], d.xquat[ids]] if ids else np.zeros((0, 7))),
                           ("hand_poses", [d.qpos[h["root_qa"]:h["root_qa"] + 7] for h in hands.values()])]:
            rows[key].append(np.array(value, copy=True))
        forces = np.zeros((len(hands), len(objects)))
        depth = 0.; step_detail = None
        for j, c in enumerate(d.contact):
            cd = -float(c.dist)
            if cd > depth:
                depth = cd
                step_detail = dict(
                    time=round(float(pt), 4), depth_m=round(cd, 5),
                    geom1=m.geom(c.geom1).name or f"geom_{c.geom1}",
                    geom2=m.geom(c.geom2).name or f"geom_{c.geom2}",
                    body1=m.body(int(m.geom_bodyid[c.geom1])).name,
                    body2=m.body(int(m.geom_bodyid[c.geom2])).name,
                )
            f = np.zeros(6); mujoco.mj_contactForce(m, d, j, f)
            first, second = contact_bodies(m, c, 0), contact_bodies(m, c, 1)
            for hi in range(len(hands)):
                for oi in range(len(ids)):
                    if (first & hand_bodies[hi] and second & object_bodies[oi]) or (second & hand_bodies[hi] and first & object_bodies[oi]):
                        forces[hi, oi] += max(0., f[0])
        rows["contact_force"].append(forces); rows["penetration"].append(depth)
        if depth > max_pen and step_detail is not None:
            max_pen, max_pen_detail = depth, step_detail
        if depth > 0.004 and step_detail is not None:
            pen_events.append(step_detail)
        for nm, adr, _ in scene_joints:
            v = float(d.qpos[adr])
            joint_stats[nm]["min"] = min(joint_stats[nm]["min"], v)
            joint_stats[nm]["max"] = max(joint_stats[nm]["max"], v)
            joint_stats[nm]["end"] = v
        if i % 250 == 0 or i == steps:
            entry = dict(t=round(float(pt), 3), src_t=round(float(st), 3), pen_mm=round(depth * 1000., 2))
            if scene_joints:
                entry["joints"] = {nm: round(float(d.qpos[adr]), 4) for nm, adr, _ in scene_joints}
            if objects:
                entry["obj_z_mm"] = {objects[oi]: round(float(d.xpos[ids[oi]][2]) * 1000., 1) for oi in range(len(objects))}
                entry["forces_N"] = {f"{hands_order[hi]}_{objects[oi]}": round(float(forces[hi, oi]), 1)
                                     for hi in range(len(hands_order)) for oi in range(len(objects)) if forces[hi, oi] > 0.05}
            timeline.append(entry)

    record(0)
    for i in range(steps):
        if i % 1000 == 0:
            charge(context)
            block_time = np.minimum(end, start + np.arange(i, min(i + 1000, steps)) * dt * speed)
            for side, hand in program["hands"].items():
                commands[side] = (
                    sample(hand["time"], hand["poses"], block_time),
                    np.stack([np.interp(block_time, hand["time"], col) for col in np.asarray(hand["joints"]).T], axis=-1),
                )
        source_time = min(end, start + i * dt * speed)
        for side, h in hands.items():
            hand = program["hands"][side]
            p, q = (values[i % 1000] for values in commands[side])
            action = dict(wrist_pos=p[:3], wrist_quat=p[3:], joints=q)
            grip = hand.get("grip")
            if grip and grip["interval"][0] <= source_time <= grip["interval"][1]:
                action["joints"] = controllers[(side, "grip")].step(d, q, dt)
            for gi, gitem in enumerate(hand.get("grips", [])):
                if gitem["interval"][0] <= source_time < gitem["interval"][1]:
                    action["joints"] = controllers[(side, "grips", gi)].step(d, action["joints"], dt)
            old = previous.get(side, dict(wrist_pos=d.mocap_pos[h["mocap"]].copy(),
                                          wrist_quat=d.mocap_quat[h["mocap"]].copy(), joints=d.ctrl[h["acts"]].copy()))
            ops = hand.get("operations", [])
            for j, item in enumerate(ops):
                a, b = item["interval"]
                if a <= source_time < b or (j == len(ops) - 1 and source_time == b):
                    key = (side, j)
                    action, report = operations.step(
                        s, side, item["operation"], (source_time - a) / (b - a),
                        action, old, controllers.get(key), (source_time - a) / speed, dt,
                        cache, key, op_states.setdefault(key, {}),
                    )
                    op_reports[str(key)] = report
            p = pose(np.r_[action["wrist_pos"], action["wrist_quat"]])
            q = array(action["joints"], (len(h["acts"]),), "controller joints")
            if np.any(q < h["bounds"][:, 0] - 1e-8) or np.any(q > h["bounds"][:, 1] + 1e-8):
                raise ValueError("Controller targets outside limits")
            command_linear = max(command_linear, float(np.linalg.norm(p[:3] - old["wrist_pos"]) / dt))
            qa, qb = np.asarray(old["wrist_quat"]), p[3:]
            relative = qa[0] * qb[1:] - qb[0] * qa[1:] - np.cross(qa[1:], qb[1:])
            angle = 2 * np.arctan2(np.linalg.norm(relative), abs(qa @ qb))
            command_angular = max(command_angular, float(angle / dt))
            d.mocap_pos[h["mocap"]] = p[:3]; d.mocap_quat[h["mocap"]] = p[3:]
            d.ctrl[h["acts"]] = q; previous[side] = action
        for key in controls:
            controls[key].append(getattr(d, key).copy())
        mujoco.mj_step(m, d)
        if not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all():
            raise FloatingPointError("Nonfinite MuJoCo state")
        record(i + 1)
        warning_count = max(warning_count, int(sum(w.number for w in d.warning)))
        if warning_count or not np.isclose(d.time, origin + (i + 1) * dt, atol=1e-8, rtol=0):
            completed = False
            break

    np.savez_compressed(out / "trajectory.npz", **rows, **controls,
                        objects=objects, hands=hands_order, state_spec=int(spec))
    np.savez_compressed(out / "final_state.npz", **snapshot(m, d))

    top_pens = []
    for ev in sorted(pen_events, key=lambda x: -x["depth_m"]):
        if all(abs(ev["time"] - x["time"]) >= 0.25 for x in top_pens):
            top_pens.append(ev)
        if len(top_pens) >= 5:
            break

    rel_poses = {}
    if len(objects) >= 2:
        ref_id = ids[0]
        ref_rot = rotation(d.xquat[ref_id]).inv()
        for oi in range(1, len(objects)):
            rel_p = ref_rot.apply(d.xpos[ids[oi]] - d.xpos[ref_id])
            rel_e = (ref_rot * rotation(d.xquat[ids[oi]])).as_euler("xyz", degrees=True)
            rel_poses[f"{objects[oi]}_in_{objects[0]}"] = dict(
                pos_mm=[round(float(x) * 1000., 2) for x in rel_p],
                euler_deg=[round(float(x), 1) for x in rel_e],
            )

    actual = np.asarray(rows["hand_poses"])
    speed_report.update(command_linear_peak_m_s=command_linear, command_angular_peak_rad_s=command_angular)
    speed_report["actual_linear_peak_m_s"] = float(np.max(np.linalg.norm(np.diff(actual[:, :, :3], axis=0), axis=-1) / dt))
    speed_report["actual_angular_peak_rad_s"] = max(
        float(np.max((rotation(actual[:-1, j, 3:]).inv() * rotation(actual[1:, j, 3:])).magnitude() / dt))
        for j in range(len(hands))
    )
    report = dict(
        mujoco_version=mujoco.__version__, steps=len(controls["ctrl"]), requested_steps=steps,
        simulation_complete=completed, prefix_only=bool(end_time is not None and end < full_end - 1e-6),
        interval_simulated=[start, end], initial_state=str(Path(context["initial_state"]).resolve()),
        state_key=initial_key, speed=speed, fps=fps, initialize_hands=initialize,
        max_penetration_m=float(max(rows["penetration"])), max_penetration_detail=max_pen_detail,
        top_penetration_events=top_pens, warnings=warning_count, operations=op_reports,
        scene_joints={k: {kk: round(vv, 5) if isinstance(vv, float) else vv for kk, vv in v.items()} for k, v in joint_stats.items()},
        relative_poses_end=rel_poses,
        hawor_similarity=_hawor_similarity(context, program, np.asarray(rows["program_time"]), actual, hands_order),
        timeline_025s=timeline, task_success=None, final_state=str(out / "final_state.npz"), output=str(out),
        speed_report=speed_report, speed_limit_ratio=None, speed_valid=True, wrist_speed_limits_enforced=False,
        execution_speed=speed, execution_duration_s=(end - start) / speed,
        source_interval=context.get("episode_interval", program["interval"]), source_time_mapping="linear_reference_only",
    )
    report["physics_valid"] = completed and report["warnings"] == 0 and report["max_penetration_m"] <= .005
    write(out / "result.json", report)
    return dict(report, output=str(out))


def replay(output, tolerance=1e-8, context=None):
    """Re-step saved native controls from each integration state, no policy calls."""
    out = Path(output); m = mujoco.MjModel.from_binary_path(str(out / "scene.mjb")); d = mujoco.MjData(m)
    worst = 0.; state = None
    with np.load(out / "trajectory.npz", allow_pickle=False) as archive:
        data = {key: archive[key] for key in archive.files}
        for i in range(len(data["ctrl"])):
            if i % 1000 == 0:
                from .budget import charge
                charge(context or {})
            mujoco.mj_setState(m, d, data["state"][i], int(data["state_spec"]))
            for key in ("ctrl", "mocap_pos", "mocap_quat"):
                getattr(d, key)[:] = data[key][i]
            mujoco.mj_step(m, d); mujoco.mj_forward(m, d)
            if state is None:
                state = np.empty_like(data["state"][i + 1])
            mujoco.mj_getState(m, d, state, int(data["state_spec"]))
            if not np.isfinite(state).all() or not np.isfinite(data["state"][i + 1]).all():
                raise FloatingPointError("Nonfinite native replay state")
            worst = max(worst, float(np.max(np.abs(state - data["state"][i + 1]), initial=0)))
    result = dict(passed=worst <= tolerance, maximum_error=worst, tolerance=tolerance)
    write(out / "replay.json", result)
    return result
