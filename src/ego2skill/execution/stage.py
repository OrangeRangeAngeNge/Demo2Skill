"""Unified single-session Codex execution: HaWoR world draft -> baseline -> progressive refinement -> verified export."""
from pathlib import Path
from ego2skill.tools.agent import session, checked
from ego2skill.tools.io import read, write
from ego2skill.tools.physics import rollout
from ego2skill.tools.export import video
from ego2skill.tools import acceptance
from ego2skill.tools.budget import Exhausted
from .program import contract


def _render_task_brief(plan):
    iv = plan.get("interval")
    intent = plan.get("intent", "")
    lines = [
        "# Task Brief (from orchestration plan)",
        f"- Source interval: {iv}",
        f"- Intent: {intent}",
        "",
        "## Planned Hand Phases & Suggested Prefix Milestones",
    ]
    milestones = []
    for side, hand in plan.get("hands", {}).items():
        seq = hand if isinstance(hand, list) else [hand]
        for p in seq:
            if not p.get("object"):
                continue
            r = p.get("release")
            if r is not None:
                milestones.append(round(float(r), 2))
            desc = p.get("description", {})
            gid = p.get("grasp_id")
            obj = p.get("object")
            g = p.get("grasp")
            mode = p.get("contact_mode")
            purp = desc.get("purpose", "")
            mot = desc.get("motion", "")
            lines.append(f"- **{side}** `{gid}` on `{obj}` [{g}, {r}] ({mode}): {purp} {mot}")
            for goal in p.get("goals", []):
                lines.append(f"  - phase goal: {goal}")
    if milestones:
        lines.append(f"- Suggested prefix `end_time` checkpoints: {sorted(set(milestones))}")
    lines += ["", "## Final Goals"]
    for goal in plan.get("goals", []):
        lines.append(f"- {goal}")
    lines += ["", "## Intent Criteria (Review Every Item Honestly)"]
    for i, crit in enumerate(plan.get("intent_criteria", []), 1):
        lines.append(f"{i}. {crit}")
    return "\n".join(lines) + "\n"


def run(context, plan, draft, root, config, max_trials=None):
    """Single persistent session refining world-space HaWoR draft with baseline + official verified export."""
    root = Path(root); work = root / "execution"
    path = write(work / "program.json", draft)
    write(work / "hawor_draft.json", draft)
    write(work / "draft.json", draft)
    agent = session(root, "execution", config, dict(context, plan=plan))
    (work / "TASK.md").write_text(_render_task_brief(plan))

    baseline_dir = work / "trial_00_baseline"
    baseline_img = []
    if (baseline_dir / "result.json").is_file() and (baseline_dir / "keyframes.jpg").is_file():
        baseline_img = [str(baseline_dir / "keyframes.jpg")]
    else:
        try:
            rollout(context, draft, baseline_dir, initialize=not context.get("continuation", False), fps=context["fps"], charge_budget=False)
            b_res = video(baseline_dir, context["video"], context["camera"], context["width"], context["height"],
                          context=context, render_video=False, check_replay=False)
            if b_res.get("keyframes") and Path(b_res["keyframes"]).is_file():
                baseline_img = [b_res["keyframes"]]
        except Exception:
            pass

    prompt = (
        f"Read TASK.md, {path}, and trial_00_baseline/result.json (plus trial_00_baseline/keyframes.jpg if present). "
        "Using hawor_draft.json as your motion anchor, refine the continuous wrist+finger trajectory so that: "
        "(1) hand paths, working height, and postures stay naturally faithful to the source video and HaWoR (no unintended drops or wild jumps), "
        "(2) all orchestration goals and intent criteria in TASK.md are genuinely achieved (verify scene_joints and relative_poses_end, not only world-frame pose), and "
        "(3) unmodified MuJoCo physics is clean (max_penetration_m <= 0.005 m, zero warnings, exact replay). "
        "Work progressively using fast prefix rollouts (end_time=..., render_video=False, check_replay=False) before full rollouts, "
        "inspect keyframes.jpg at milestones, and maintain best_program.json checkpoints. "
        "Preserve frozen goals, intent_criteria, and actual continuation state (never reset objects). "
        "When ready for official full verification, return {program:absolute_path}."
    )
    if context.get("initial_hand_support") and not context.get("continuation"):
        prompt += " Initially held objects retain their reconstructed poses; fit initial wrist/fingers to support them from step 0."

    rounds = int(max_trials) if max_trials and int(max_trials) > 0 else 6
    result = None; stop = "max_rounds"
    try:
        for i in range(rounds):
            program = checked(agent, prompt, lambda a: contract(context, read(a["program"]), draft),
                              work / f"validation_{i}.json", images=baseline_img if i == 0 else ())
            write(path, program)
            attempt = work / f"attempt_{i}"
            rollout(context, program, attempt, initialize=not context.get("continuation", False), fps=context["fps"])
            result = video(attempt, context["video"], context["camera"], context["width"], context["height"], context=context)
            result = acceptance.finish(program, attempt)
            criteria = program.get("intent_criteria", [])
            kf = result.get("keyframes")
            imgs = [kf] if kf and Path(kf).is_file() else []
            review = checked(
                agent,
                f"Inspect {attempt}/result.json (including scene_joints, relative_poses_end, max_penetration_detail, hawor_similarity), "
                f"{attempt}/keyframes.jpg and {attempt}/comparison.mp4. "
                f"Review these intent criteria IN ORDER: {criteria}. "
                "Also check video similarity (working height, natural posture, no unintended drops/re-pickups). "
                "Return {intent_checks:[{criterion:exact_text,verdict:pass|fail|unverified,reason:string,"
                "evidence:[absolute_existing_paths_in_this_trial]}], remaining_issues:[string]}. "
                "Visual review cannot override physical failure.",
                lambda a: acceptance.review(a, criteria, attempt),
                work / f"review_errors_{i}.json",
                images=imgs,
            )
            result = acceptance.finish(program, attempt, review)
            write(root / "result.json", result)
            if result["task_success"] and not review.get("remaining_issues"):
                stop = "passed"; break
            acc = result.get("acceptance")
            rem = review.get("remaining_issues", [])
            prompt = (
                f"Polish {path} using {attempt}/result.json and {attempt}/keyframes.jpg. "
                f"Current verdicts={acc}, remaining_issues={rem}. "
                "Fix ONLY the remaining gaps (penetration peaks, goal/relative-pose gaps, any drop, or video-height drift) "
                "WITHOUT breaking what already works and WITHOUT drifting from the source video. "
                "Keep goals, intent_criteria, and continuation state intact. Return {program:absolute_path}."
            )
    except Exhausted as exc:
        stop = str(exc)
    if result is None:
        result = dict(task_success=False, simulation_complete=False,
                      acceptance=dict.fromkeys(("execution", "process", "result", "intent"), "unverified"))
    result["stop_reason"] = stop
    write(root / "result.json", result)
    return result
