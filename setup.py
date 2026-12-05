"""Ship the single repository skill catalog alongside the Python package."""

from pathlib import Path
from setuptools import setup

# Calibrated meshes/states remain external. Only instructions and reference source
# are packaged; new skill folders are discovered without a maintained file list.
root = Path(__file__).parent
files = {}
for path in sorted((root / "skills").rglob("*")):
    if not path.is_file() or path.suffix not in {".md", ".json", ".py", ".yaml"}:
        continue
    relative = path.relative_to(root)
    if "__pycache__" in path.parts or "assets" in relative.parts:
        continue
    target = str(Path("share/ego2skill") / relative.parent)
    files.setdefault(target, []).append(str(relative))
setup(data_files=list(files.items()))
