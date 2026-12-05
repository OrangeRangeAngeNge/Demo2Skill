"""Deterministic world-space HaWoR draft builder."""
from pathlib import Path
from ego2skill.tools.io import write


def run(context, plan, root, config=None):
    from .program import compile
    work = Path(root) / "mapping"
    ref_path = work / "hawor_world_ref.npz"
    draft = compile(context, plan, ref_output=ref_path)
    path = write(work / "program.json", draft)
    if ref_path.is_file():
        context["hawor_world_ref"] = str(ref_path.resolve())
    write(work / "result.json", dict(program=path, method="deterministic_hawor_world_ik", physical_success=False))
    return draft
