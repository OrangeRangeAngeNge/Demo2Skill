## Minimal Execution Tools

Read `context.json` with `ego2skill.tools.io.read`. Poses are world metres `[x, y, z, qw, qx, qy, qz]` (unit wxyz quaternion); finger vectors match model actuator order.

```python
from ego2skill.tools.io import read, write, scene
from ego2skill.tools import observe, physics, export

c = read("context.json")
s = scene(c)  # disposable MuJoCo copy (.m, .d, .hand(side), .pose, .distance)
observe.inspect(c, "scene.json")
observe.source_frame(c["video"], time=1.0, output="src_1s.png")

# Fast prefix physics test (~2-5s; skips mp4 & replay, still renders 3-view keyframes.jpg!):
rep = physics.rollout(c, prog, "trials/t01", initialize=not c.get("continuation", False), end_time=4.5)
export.video("trials/t01", c["video"], c["camera"], c["width"], c["height"], context=c, render_video=False, check_replay=False)

# Full verified run (comparison.mp4 + 3-view keyframes.jpg + exact replay):
rep = physics.rollout(c, prog, "trials/full", initialize=not c.get("continuation", False))
export.video("trials/full", c["video"], c["camera"], c["width"], c["height"], context=c)
```

## Program Format
`program.json` contains:
- `interval: [start, end]` and optional positive `execution_speed` (both freely editable; independent of source video length).
- `objects: [body names]`, `goals`, `intent_criteria`, `constraints` (preserve `goals` and `intent_criteria`).
- `hands: {left/right: {time, poses, joints, joint_names, phases}}`: pure continuous wrist + finger curves (linear pos/joints, SLERP quaternions). Prefer direct smooth wrist + finger trajectories over complex controllers.
- **Physical bottom lines**: unmodified MuJoCo physics, exact `replay` pass, joints within limits, no single-step teleportation jumps (smooth transitions only), and exact continuation start state when `context.continuation` is true.
- For `context.initial_hand_support`, fit initial wrist and fingers around already-supported objects from the first physics step (no artificial pickup).

## Core Objectives (All Three Matter)
1. **Stay faithful to the source video & HaWoR trajectory**: Treat `hawor_draft.json` as your motion anchor. Keep hand paths, natural working height (do not lift objects unnecessarily high), wrist orientations, and postures close to the video. Make minimal, local, human-like physical fixes and avoid unintended drops or extra re-pickups.
2. **Accomplish all orchestration goals & intent criteria**: Read `TASK.md` and `context.json` (`plan`). Check `result.json` -> `scene_joints` (all non-hand articulated joints including latches/springs/hinges), `relative_poses_end`, and `goal_checks`.
3. **Clean physics**: Aim for `max_penetration_m <= 0.005` (5 mm), zero warnings, and exact `replay`.

## Progressive Workflow (Prevent Drift)
1. Inspect `trial_00_baseline/result.json` and view `trial_00_baseline/keyframes.jpg` (Source | Sim Ego | Sim 3D Oblique) first.
2. Lock down earliest stages first with fast prefix rollouts (`end_time=...`, `render_video=False, check_replay=False`), inspecting `result.json` (`max_penetration_detail`, `scene_joints`, `relative_poses_end`, `hawor_similarity`, `timeline_025s`) and `keyframes.jpg` at milestones.
3. Keep `best_program.json`. Whenever an edit drifts away from the video, drops an object, or worsens physics, revert to `best_program.json` instead of stacking patches on a broken draft.
