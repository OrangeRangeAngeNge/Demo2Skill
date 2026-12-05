"""One persistent session per pipeline stage with stage-scoped instructions."""
from pathlib import Path
import hashlib
import shutil
import sys
from ego2skill.common.codex import CodexSession
from .io import write


def checked(agent, prompt, validate, error_path, attempts=3, images=()):
    """Bounded correction of structured responses; preserve rejected responses."""
    failures = []
    for i in range(attempts):
        answer = agent.ask(prompt, images=images) if (i == 0 and images) else agent.ask(prompt)
        try:
            return validate(answer)
        except (ValueError, TypeError, KeyError, OSError) as exc:
            failures.append(dict(answer=answer, error=str(exc)))
            write(error_path, failures)
            prompt = f"Correct the previous response: {exc}. Return corrected JSON."
    raise ValueError(f"Invalid response after {attempts} attempts; see {error_path}")


def session(root, name, config, context, *, include_skills=False):
    root = Path(root).resolve()
    run = Path(context["run"]).resolve()
    home = Path(config["codex"]["home"]).expanduser().resolve()
    run_id = run.name + "-" + hashlib.sha256(str(run).encode()).hexdigest()[:8]
    work = home / "workspaces" / run_id / root.relative_to(run) / name
    alias = root / name
    work.parent.mkdir(parents=True, exist_ok=True)
    if alias.is_symlink():
        if alias.resolve() != work:
            raise ValueError(f"Workspace belongs to another runtime: {alias}")
    else:
        if work.exists():
            raise ValueError(f"Workspace already exists without its pipeline alias: {work}")
        if alias.exists():
            shutil.move(str(alias), str(work))
        else:
            work.mkdir()
        alias.symlink_to(work, target_is_directory=True)
    work.mkdir(parents=True, exist_ok=True)
    write(work / "context.json", context)
    guidance = ""
    if include_skills:
        from ego2skill.skill_registry import install
        guidance = install(work)
    instructions = (Path(__file__).parents[1] / "TOOLS.md").read_text()
    (work / "AGENTS.md").write_text(
        f"Python: {sys.executable}\nRead context.json. All returned paths must be absolute.\n"
        "Never edit package source, scene XML/assets, dynamics, friction, or collisions.\n"
        "Never add external forces, teleport objects, or launch other model CLIs.\n"
        + guidance + "\n" + instructions
    )
    from .budget import Session
    return Session(CodexSession(config["codex"], work, root / "sessions" / name), context)
