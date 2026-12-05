# Reconstruction Skills Library

This directory stores reusable Real2Sim modeling and mechanism-verification skills (`<skill-name>/SKILL.md`) accumulated automatically across completed reconstruction runs.

Each run snapshots this library into `workspace/reconstruction_skills/` for read-only BM25 lookup (`tools/skill_search.py`). Newly authored skills under `workspace/skill_updates/<name>/SKILL.md` are published here only after passing package checks and never overwrite existing entries.
