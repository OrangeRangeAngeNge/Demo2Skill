"""Input: video/config. Output: task episodes with world-space HaWoR drafts, unified physical refinement, and exact export."""
import argparse
import os
from pathlib import Path
import traceback
from ego2skill.tools.io import read, write
from ego2skill.tools.contracts import state_key, handoff


def run(options):
    from ego2skill.common.video import VideoOptions, VideoRun
    from ego2skill.reconstruction.stage import run as reconstruct
    from ego2skill.orchestration import stage as orchestration
    from ego2skill.execution import alignment
    from ego2skill.tools import budget
    from ego2skill.execution import stage as execution
    root = Path(options.output).resolve()
    root.mkdir(parents=True, exist_ok=False)
    (root / "tmp").mkdir()
    os.environ["TMPDIR"] = str(root / "tmp")
    max_trials = getattr(options, "max_trials", 0)
    context = VideoRun(VideoOptions(
        video=options.video, output=str(root), llm_config=options.llm_config, gpu_lock="",
        reuse_reconstruction=options.reuse_reconstruction, reuse_assets=options.reuse_assets,
        initial_state=options.initial_state, max_trials=max_trials,
        hand_collision=getattr(options, "hand_collision", None)))
    config = read(options.llm_config)
    try:
        reconstructed = reconstruct(context)
        assets = reconstructed["assets"]; info = assets["source_video"]
        current = dict(video=context.video, scene=assets["scene"], initial_state=assets["initial_state"],
                       run=str(root), fps=info["fps"], duration=(info["frame_count"] - 1) / info["fps"],
                       width=info["width"], height=info["height"], camera="ego", continuation=False)
        from ego2skill.reconstruction.hand_support import supports
        current["initial_hand_support"] = supports(reconstructed["model"])
        current["model_timeout"] = getattr(options, "model_timeout", 0)
        current["hand_tracker"] = getattr(options, "hand_tracker", "hawor")
        current["state_key"] = state_key(current)
        from ego2skill.tools.camera import prepare
        current.update(prepare(current, root / "reconstruction", root / "calibration"))
        if options.reconstruct_only:
            context.status("reconstructed", assets=assets)
            return write(root / "result.json", dict(stage="reconstructed", assets=assets))
        current["budget_files"] = [budget.start(
            root,
            getattr(options, "max_model_calls", 0),
            getattr(options, "max_total_trials", 0),
            getattr(options, "max_seconds", 0),
        )]
        context.status("orchestration_and_tracking")
        episodes = orchestration.run(current, root, config)
        results = []
        for i, episode in enumerate(episodes):
            directory = root / "episodes" / f"{i:03d}"
            episode_context = dict(
                current,
                episode_interval=episode["interval"],
                budget_files=current["budget_files"] + [budget.start(
                    directory,
                    getattr(options, "episode_model_calls", 0),
                    max_trials,
                    getattr(options, "episode_seconds", 0),
                )],
            )
            context.status("hawor_draft", episode=i)
            draft = alignment.run(episode_context, episode, directory, config)
            context.status("joint_trial", episode=i)
            result = execution.run(episode_context, episode, draft, directory, config, max_trials)
            results.append(result)
            if not result["task_success"]:
                break
            current = handoff(current, result)
        outcomes = [r["task_success"] for r in results]
        result = dict(
            stage="finished" if len(results) == len(episodes) and all(outcomes) else "incomplete",
            episodes=results, final_state=current["initial_state"],
            task_success=False if False in outcomes else (True if all(x is True for x in outcomes) else None),
            physics_valid=all(r.get("physics_valid", False) for r in results) if results else False,
            stop_reason=next((r.get("stop_reason", "failed") for r in results if not r["task_success"]), "passed"),
        )
        write(root / "result.json", result); context.status(result["stage"], result=result)
        return result
    except budget.Exhausted as exc:
        result = dict(stage="incomplete", task_success=False, episodes=locals().get("results", []), stop_reason=str(exc))
        write(root / "result.json", result); context.status("incomplete", result=result)
        return result
    except BaseException as exc:
        (root / "error.txt").write_text(traceback.format_exc())
        context.status("failed", error=str(exc))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video")
    parser.add_argument("--output", required=True, help="New run directory; existing paths are rejected")
    parser.add_argument("--llm-config", required=True)
    parser.add_argument("--reuse-reconstruction")
    parser.add_argument("--reuse-assets")
    parser.add_argument("--initial-state")
    parser.add_argument("--reconstruct-only", action="store_true")
    parser.add_argument("--hand-collision", choices=("mesh", "capsule"))
    parser.add_argument("--hand-tracker", choices=("hawor",), default="hawor")
    parser.add_argument("--max-trials", type=int, default=0, help="Physics trial limit per episode; 0 = unlimited")
    parser.add_argument("--max-model-calls", type=int, default=0, help="0 = unlimited")
    parser.add_argument("--episode-model-calls", type=int, default=0, help="0 = unlimited")
    parser.add_argument("--max-total-trials", type=int, default=0, help="0 = unlimited")
    parser.add_argument("--max-seconds", type=int, default=0, help="0 = unlimited")
    parser.add_argument("--model-timeout", type=int, default=0, help="0 = unlimited")
    parser.add_argument("--episode-seconds", type=int, default=0, help="0 = unlimited")
    options = parser.parse_args()
    for name in ("max_trials", "max_model_calls", "episode_model_calls", "max_total_trials", "max_seconds", "model_timeout", "episode_seconds"):
        if getattr(options, name) < 0:
            parser.error(f"--{name.replace(chr(95), chr(45))} cannot be negative")
    run(options)


if __name__ == "__main__":
    main()
