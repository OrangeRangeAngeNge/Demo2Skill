"""Shared guidance catalog. Discovery and reading never execute a skill."""

import json
from pathlib import Path
import shutil
import time
import sysconfig

ROOT = Path(__file__).resolve().parents[2] / "skills"
if not ROOT.is_dir():
    ROOT = Path(sysconfig.get_path("data")) / "share/ego2skill/skills"
CATEGORIES = ("reconstruction", "grasping", "in_hand", "trajectory")


def catalog(category=None):
    if category is not None and category not in CATEGORIES:
        raise ValueError("Unknown skill category: " + str(category))
    result = {}
    for path in sorted(ROOT.glob("*/*/manifest.json")):
        item = json.loads(path.read_text())
        if category is not None and item["category"] != category:
            continue
        name = item["id"]
        if name in result:
            raise ValueError("Duplicate skill id: " + name)
        header = (path.parent / "SKILL.md").read_text().split("---", 2)[1]
        description = next(
            line.split(":", 1)[1].strip()
            for line in header.splitlines()
            if line.startswith("description:")
        )
        result[name] = dict(
            item, description=description, path=str(path.parent / "SKILL.md")
        )
    return result


def record(work, event, **details):
    """Append provenance, not a success claim or execution trigger."""
    path = Path(work) / "skill_events.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        stream.write(
            json.dumps(dict(time_ns=time.time_ns(), event=event, **details)) + "\n"
        )


def read(name, work=None):
    saved = Path(work) / "skill_catalog.json" if work is not None else None
    entries = json.loads(saved.read_text()) if saved is not None and saved.exists() else catalog()
    item = entries[name]
    if work is not None:
        record(work, "read", skill=name)
    return dict(item, instructions=Path(item["path"]).read_text())


def install(work, categories=CATEGORIES):
    """Snapshot complete resources; native Codex discovery uses flat skill folders."""
    work = Path(work)
    rows = {
        name: item for name, item in catalog().items() if item["category"] in categories
    }
    manifest = work / "skill_catalog.json"
    cached = json.loads(manifest.read_text()) if manifest.exists() else {}
    for name, item in rows.items():
        if name in cached and Path(cached[name]["path"]).exists():
            rows[name] = cached[name]
            continue
        dest = work / ".agents/skills" / name
        if not dest.exists():
            shutil.copytree(
                Path(item["path"]).parent,
                dest,
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
            )
        item["path"] = str(dest / "SKILL.md")
    cached.update(rows)
    manifest.write_text(json.dumps(cached, indent=2))
    record(work, "available", skills=list(rows))
    return "\nSKILL GUIDANCE: read skill_catalog.json and applicable SKILL.md. Skills offer instructions and proposal tools only. Selection does not apply changes, install controllers or add waits. Explicitly submit edits and record adopted candidates and test outcomes.\n"
