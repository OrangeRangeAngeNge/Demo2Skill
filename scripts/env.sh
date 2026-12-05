#!/usr/bin/env bash
# Source this file from the Demo2Skill repository root before running the pipeline:
#   source scripts/env.sh
DEMO2SKILL_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export DEMO2SKILL_ROOT
export PYTHONPATH="$DEMO2SKILL_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
