"""Input: plan, executed program/states, intent review. Output: physics/goal/intent verdicts and process diagnostics."""
from pathlib import Path
import numpy as np
from .io import read, write, pose
from .motion import rotation
from .hand import evaluate_program, measure


def goal_checks(output, goals, source_time=None):
    """Input: saved execution + targets + optional time. Output: measured goal checks."""
    if not goals:
        return []
    import mujoco
    out = Path(output); m = mujoco.MjModel.from_binary_path(str(out / "scene.mjb")); d = mujoco.MjData(m)
    with np.load(out / "trajectory.npz") as data:
        clock = data["program_time"] if "program_time" in data else data["source_time"]
        index = -1 if source_time is None else min(np.searchsorted(clock, source_time), len(data["state"]) - 1)
        mujoco.mj_setState(m, d, data["state"][index], int(data["state_spec"]))
    mujoco.mj_forward(m, d); checks = []
    for goal in goals:
        if "flex" in goal:
            from .flex import measure as flex_measure
            checks.append(dict(goal=goal, **flex_measure(m, d, goal)))
            continue
        if "body" in goal:
            b = m.body(goal["body"]).id; target = pose(goal["pose"])
            distance = float(np.linalg.norm(d.xpos[b] - target[:3]))
            angle = float((rotation(d.xquat[b]).inv() * rotation(target[3:])).magnitude())
            passed = distance <= goal["position_tolerance_m"] and angle <= goal["rotation_tolerance_rad"]
            checks.append(dict(goal=goal, passed=bool(passed), distance_m=distance, angle_rad=angle))
        else:
            j = m.joint(goal["joint"]); actual = float(d.qpos[j.qposadr[0]])
            checks.append(dict(goal=goal, actual=actual, passed=abs(actual - goal["value"]) <= goal["tolerance"]))
    return checks


def assess(output, goals):
    out = Path(output); checks = goal_checks(out, goals)
    report = read(out / "result.json")
    report.update(goal_checks=checks, task_success=(all(c["passed"] for c in checks) and report["physics_valid"]) if checks else None)
    write(out / "result.json", report)
    return report


def process(program, output):
    reports = evaluate_program(program, output); cooperation = []
    lookup = {e["grasp_id"]: (side, e) for side, h in program["hands"].items() for e in h.get("phases", []) if e.get("grasp_id")}
    with np.load(Path(output) / "trajectory.npz") as data:
        hands_list = list(data["hands"]); objs_list = list(data["objects"])
        for rule in program.get("constraints", []):
            if rule["type"] == "covers" and rule["support"] in lookup and rule["action"] in lookup:
                side, support = lookup[rule["support"]]; _, action = lookup[rule["action"]]
                if side in hands_list and support.get("object") in objs_list:
                    span = dict(support, grasp=action["grasp"], release=action["release"])
                    m = measure(data, hands_list.index(side), objs_list.index(support["object"]), span)
                    passed = support["grasp"] <= action["grasp"] < action["release"] <= support["release"] and m["contact_valid"]
                    cooperation.append(dict(rule=rule, passed=bool(passed), measured=m))
            elif rule.get("first") in lookup and rule.get("second") in lookup:
                first, second = lookup[rule["first"]][1], lookup[rule["second"]][1]
                cooperation.append(dict(rule=rule, passed=first["release"] <= second["grasp"] and reports.get(first["grasp_id"], {}).get("passed", False)))
    return reports, cooperation


def review(answer, criteria, output):
    checks = answer["intent_checks"]
    if len(checks) != len(criteria):
        raise ValueError("Review every frozen intent criterion")
    root = Path(output).resolve()
    for criterion, check in zip(criteria, checks):
        if check["criterion"] != criterion or check["verdict"] not in ("pass", "fail", "unverified"):
            raise ValueError("Intent review changed criteria or used invalid verdict")
        if not check.get("reason") or not check.get("evidence"):
            raise ValueError("Intent review needs a reason and executed evidence paths")
        for value in check["evidence"]:
            path = Path(value).resolve()
            if not path.is_relative_to(root) or not path.is_file():
                raise ValueError("Intent evidence must belong to this executed trial")
    return answer


def finish(program, output, intent=None):
    out = Path(output); result = read(out / "result.json")
    phases, cooperation = process(program, out)
    # Episode-level goals decide numeric result; phase metrics/goals remain diagnostics to avoid false rejection on in-hand motion.
    ep_goals = goal_checks(out, program.get("goals", []))
    phase_goals = [c for r in phases.values() for c in r.get("goal_checks", [])]
    goals = ep_goals if ep_goals else phase_goals
    executed = result["physics_valid"] and result.get("replay", {}).get("passed", False)
    intended = [c["verdict"] for c in (intent or {}).get("intent_checks", [])]
    verdicts = dict(
        execution="pass" if executed else "fail",
        process="pass" if result["simulation_complete"] else "fail",
        result=("pass" if all(c["passed"] for c in goals) else "fail") if goals and result["simulation_complete"] else "unverified",
        intent=("fail" if "fail" in intended else "pass" if all(v == "pass" for v in intended) else "unverified") if intended else "unverified",
    )
    if len(intended) != len(program.get("intent_criteria", [])):
        verdicts["intent"] = "unverified"
    result.update(
        acceptance=verdicts, interactions=phases, cooperation=cooperation,
        goal_checks=ep_goals + phase_goals, visual_review=intent or {},
        task_success=all(v == "pass" for v in verdicts.values()),
    )
    write(out / "result.json", result)
    return result
