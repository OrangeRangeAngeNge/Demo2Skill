"""Input: run directory and optional limits. Output: persisted usage counter; 0/None means unlimited."""
from pathlib import Path
import time
import fcntl
import json
from .io import write

UNLIMITED_TIMEOUT = 1e9


class Exhausted(RuntimeError):
    pass


def _opt(value):
    if value is None:
        return None
    v = float(value)
    if v < 0:
        raise ValueError("Budget limits cannot be negative")
    return None if v == 0 else v


def start(root, calls=None, trials=None, seconds=None):
    c, t, s = _opt(calls), _opt(trials), _opt(seconds)
    return write(
        Path(root) / "budget.json",
        dict(
            limits=dict(calls=None if c is None else int(c), trials=None if t is None else int(t)),
            used=dict(calls=0, trials=0),
            deadline=None if s is None else time.time() + s,
        ),
    )


def _charge(path, kind):
    with open(path, "r+") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        record = json.load(stream)
        deadline = record.get("deadline")
        remaining = None if deadline is None else deadline - time.time()
        limit = record["limits"].get(kind) if kind else None
        if (remaining is not None and remaining <= 0) or (
            kind and limit is not None and record["used"][kind] >= limit
        ):
            raise Exhausted(f"Episode budget exhausted: {kind or 'time'}; see {path}")
        if kind:
            record["used"][kind] += 1
            stream.seek(0)
            json.dump(record, stream, indent=2)
            stream.truncate()
    return remaining


def charge(context, kind=None):
    paths = context.get("budget_files", []) or (
        [context["budget_file"]] if context.get("budget_file") else []
    )
    caps = []
    mt = _opt(context.get("model_timeout"))
    if mt is not None:
        caps.append(mt)
    for path in paths:
        rem = _charge(path, kind)
        if rem is not None:
            caps.append(rem)
    return min(caps) if caps else UNLIMITED_TIMEOUT


class Session:
    def __init__(self, agent, context):
        self.agent, self.context = agent, context

    def ask(self, *args, **kwargs):
        remaining = charge(self.context, "calls")
        req = _opt(kwargs.get("timeout"))
        if req is not None:
            kwargs["timeout"] = min(req, remaining)
        else:
            kwargs["timeout"] = remaining
        return self.agent.ask(*args, **kwargs)
