"""Paths, options and status for one video run; no stage logic."""

from dataclasses import dataclass
from pathlib import Path
import json
import os
import time
from ego2skill.dataset import dump
from ego2skill.common.timing import Timings


@dataclass
class VideoOptions:
    video: str
    output: str
    llm_config: str
    gpu_lock: str
    reuse_reconstruction: str | None = None
    reuse_assets: str | None = None
    initial_state: str | None = None
    single_episode: bool = False
    target_object: str | None = None
    grasp_only: bool = False
    max_trials: int = 14
    hand_collision: str | None = None


class VideoRun:
    def __init__(self, options):
        self.options = options
        self.root = Path(options.output).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.video = str(Path(options.video).resolve())
        (self.root / "video.txt").write_text(self.video)
        dump(self.root / "llm.json", json.loads(Path(options.llm_config).read_text()))
        os.environ["EGO2SKILL_CONFIG"] = str(self.root / "llm.json")
        self.timings = Timings(self.root)

    def status(self, stage, **extra):
        dump(
            self.root / "status.json",
            dict(
                stage=stage,
                pid=os.getpid(),
                updated_unix_s=time.time(),
                final_audit="disabled",
                max_trials=self.options.max_trials,
                **extra,
            ),
        )

    def cached(self, path, function, *args, **kwargs):
        if path.exists():
            return json.loads(path.read_text())
        value = function(*args, **kwargs)
        dump(path, value)
        return value
