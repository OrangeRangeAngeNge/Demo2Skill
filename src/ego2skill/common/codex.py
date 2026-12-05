"""Persistent Codex CLI transport for a pipeline stage agent.

This module knows nothing about grasping prompts or physical success. Backend
failures retain the observed session ID so a caller can resume the same session.
"""
from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path
import queue
import re
import signal
import subprocess
import threading
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Iterable


MODEL = "gpt-5"
EFFORT = "low"


class BackendError(RuntimeError):
    """Transport/session failure; never evidence that a grasp is infeasible."""

    def __init__(self, message: str, *, kind: str = "backend_error", turn_dir=None):
        super().__init__(message)
        self.kind = kind
        self.turn_dir = Path(turn_dir) if turn_dir is not None else None


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write_json(path: Path, value: Any) -> None:
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def _json_answer(value: str) -> dict:
    value = value.strip()
    trailer = ''
    if value.startswith("```"):
        match = re.match(r"```(?:json)?\s*\n(.*?)\n?```", value, re.DOTALL | re.IGNORECASE)
        if not match:
            raise ValueError("Malformed fenced JSON answer")
        trailer=value[match.end():].strip();value=match.group(1).strip()
    def unique_pairs(pairs):
        result={}
        for key,item in pairs:
            if key in result:raise ValueError('Duplicate JSON key: '+key)
            result[key]=item
        return result
    decoder=json.JSONDecoder(object_pairs_hook=unique_pairs)
    answer,end=decoder.raw_decode(value)
    trailer=(value[end:]+' '+trailer).strip()
    if not isinstance(answer, dict):
        raise ValueError("Final answer must be a JSON object")
    # Only a leading object is authoritative. Do not guess between objects or
    # extract JSON embedded in prose; ask the same session to clarify instead.
    if trailer:
        if any(c in trailer for c in '{}[]') or '```' in trailer:
            raise ValueError('Ambiguous structured content after JSON object')
        try:decoder.raw_decode(trailer)
        except ValueError:pass
        else:raise ValueError('Multiple JSON values in final answer')
    return answer


def _kill_process_group(process: subprocess.Popen) -> None:
    """Stop the CLI and tools it spawned, including on timeout/cancellation."""
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        process.wait(timeout=2)
    except subprocess.TimeoutExpired:
        pass
    # A tool can survive its CLI parent, so also kill the group after wait().
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait(timeout=5)


class CodexSession:
    """Codex conversation rooted in ``work``, with external session logs.

    ``config`` is the flat Codex configuration, including a persistent ``home``.
    ``binary`` may name the existing proxy wrapper. Environment variables are
    inherited, including PYTHONPATH, MuJoCo rendering and numerical-library flags.
    The sandbox is explicit and is never silently relaxed after a failure.
    """

    def __init__(self, config: dict, work: Path, session_dir: Path):
        self.config = dict(config)
        self.model = self.config.get("model", MODEL)
        self.effort = self.config.get("reasoning_effort", EFFORT)
        self.work = Path(work).expanduser().resolve()
        self.session_dir = Path(session_dir).expanduser().resolve()
        if self.session_dir == self.work or self.session_dir.is_relative_to(self.work):
            raise ValueError("Session logs must be outside the agent writable work directory")
        if not self.config.get("home"):
            raise ValueError("Codex config.home must name a persistent CODEX_HOME")
        self.home = Path(self.config["home"]).expanduser().resolve()
        self.sandbox = self.config.get("sandbox", "workspace-write")
        if self.sandbox not in ("read-only", "workspace-write", "danger-full-access"):
            raise ValueError("Unsupported Codex sandbox")
        self.work.mkdir(parents=True, exist_ok=True)
        self.session_dir.mkdir(parents=True, exist_ok=True)
        self.home.mkdir(parents=True, exist_ok=True)
        self.state_path = self.session_dir / "session.json"

    @property
    def session_id(self) -> str | None:
        state = self._state()
        return state["session_id"] if state else None

    def _state(self) -> dict | None:
        if not self.state_path.exists():
            return None
        try:
            state = json.loads(self.state_path.read_text())
            if not isinstance(state, dict) or not isinstance(state.get("session_id"), str) or not state["session_id"]:
                raise ValueError("Missing session_id")
            for key, expected in (("codex_home", str(self.home)), ("work", str(self.work)), ("model", self.model), ("reasoning_effort", self.effort)):
                if state.get(key) != expected:
                    raise ValueError(f"Session {key} does not match configured value")
            return state
        except (OSError, ValueError) as exc:
            raise BackendError(f"Invalid session state; refusing to start a new session: {exc}", kind="session_mismatch") from exc

    @contextmanager
    def _lock(self):
        with (self.session_dir / "session.lock").open("a+") as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise BackendError("This Codex session already has an active call", kind="session_busy") from exc
            try:
                yield
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)

    def _command(self, previous, answer_path: Path, images: Iterable[Path]) -> list[str]:
        binary = self.config.get("binary", "codex")
        command = list(binary) if isinstance(binary, (list, tuple)) else [str(binary)]
        command += [
            "--strict-config", "--ask-for-approval", "never", "--sandbox", self.sandbox,
            "-c", "model_reasoning_effort=" + json.dumps(self.effort),
            "-c", 'shell_environment_policy.inherit="all"',
            "--model", self.model, "-C", str(self.work), "exec",
        ]
        tier=self.config.get("service_tier")
        if tier and tier != "default":
            command[ len(command)-1:len(command)-1 ] = ["-c", "service_tier="+json.dumps(tier)]
        if previous:
            command += ["resume", previous["session_id"]]
        command += ["--ignore-user-config", "--ignore-rules", "--skip-git-repo-check", "--json", "-o", str(answer_path)]
        for image in images:
            command += ["--image", str(image)]
        return command + ["-"]

    def _environment(self) -> dict[str, str]:
        env = os.environ.copy()
        env.update({str(key): str(value) for key, value in self.config.get("env", {}).items()})
        env["CODEX_HOME"] = str(self.home)
        if self.config.get("proxy"):
            env["EGO2SKILL_CODEX_PROXY"] = str(self.config["proxy"])
        for key, directory in (("TMPDIR", ".tmp"), ("MPLCONFIGDIR", ".mpl")):
            path = self.work / directory
            path.mkdir(exist_ok=True)
            env[key] = str(path)
        return env

    def ask(self, prompt: str, images=(), label=None, timeout=1200) -> dict:
        """Run one turn; return its final JSON object or a recorded BackendError."""
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("A nonempty prompt is required")
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        image_paths = tuple(Path(image).expanduser().resolve() for image in images)
        for image in image_paths:
            if not image.is_file():
                raise ValueError(f"Image does not exist: {image}")
        with self._lock():
            deadline=time.monotonic()+float(timeout)
            for attempt in range(3):
                remaining=deadline-time.monotonic()
                if remaining<=0:raise BackendError('Answer recovery exceeded turn timeout',kind='timeout')
                try:
                    return self._ask_locked(prompt, image_paths,label if attempt==0 else str(label or 'turn')+'_recovery_'+str(attempt),remaining)
                except BackendError as exc:
                    if attempt==2:raise
                    if exc.kind=='resume_unavailable':
                        # This fails before a turn starts: recover with a documented
                        # new persistent thread, replaying public inputs/answers only.
                        history=[]; recovered_images=list(image_paths)
                        turns=sorted((self.session_dir/'turns').glob('*/request.json'))
                        for path in list(dict.fromkeys(turns[:1]+turns[-8:])):
                            request=json.loads(path.read_text())
                            answer=path.with_name('answer.json')
                            history.append(dict(prompt=request['prompt'],answer=json.loads(answer.read_text()) if answer.exists() else None))
                            recovered_images.extend(Path(v) for v in request.get('images',[]) if Path(v).is_file())
                        archived=self.session_dir/('session_unavailable_'+uuid.uuid4().hex+'.json')
                        self.state_path.replace(archived)
                        _write_json(archived.with_suffix('.recovery.json'),dict(reason=str(exc),source_turn=str(exc.turn_dir),mode='new thread with public context; do not repeat completed tools'))
                        prompt=('Previous thread resume is unavailable. Continue from the workspace and recorded results. '
                                'Inspect existing files before acting; do not repeat completed simulations. '
                                'Public conversation context:\n'+json.dumps(history)+'\nCURRENT REQUEST:\n'+prompt)
                        image_paths=tuple(dict.fromkeys(recovered_images))
                        continue
                    if exc.kind!='invalid_answer':raise
                    prompt=('Your last final answer could not be parsed: '+str(exc)+
                            '\nReturn the SAME result as exactly one JSON object. No Markdown or extra text. '
                            'Do not run tools, repeat simulations, or perform new work; only repair the answer format.')
                    image_paths=()

    def _ask_locked(self, prompt: str, images: tuple[Path, ...], label, timeout: float) -> dict:
        previous = self._state()
        # Ignore ambient repository rules, and always supply this stage's
        # own contract explicitly (including on resumed turns).
        instructions = self.work / 'AGENTS.md'
        if instructions.is_file():
            prompt = instructions.read_text() + '\n\nCURRENT TASK:\n' + prompt
        prompt += ('\n\nFINAL RESPONSE CONTRACT: Return exactly one valid JSON object matching the task fields. '
                   'No Markdown fences, prose before/after, or multiple JSON values. Put any explanation inside a JSON string field. '
                   'Do not claim success that is not supported by tool measurements.')
        safe_label = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(label or "turn"))[:80]
        turn_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "_" + safe_label + "_" + uuid.uuid4().hex[:8]
        turn_dir = self.session_dir / "turns" / turn_id
        turn_dir.mkdir(parents=True)
        answer_path = turn_dir / "answer.txt"
        command = self._command(previous, answer_path, images)
        _write_json(turn_dir / "request.json", {
            "prompt": prompt, "images": [str(image) for image in images],
            "session_id": previous["session_id"] if previous else None,
            "model": self.model, "reasoning_effort": self.effort, "sandbox": self.sandbox,
            "codex_home": str(self.home), "work": str(self.work),
            "timeout_seconds": timeout, "command": command, "started_at": _now(),
        })
        result: dict[str, Any] = {"turn_id": turn_id, "status": "running", "usage": [], "started_at": _now()}
        process = None
        reader = None
        writer = None
        event_queue: queue.Queue = queue.Queue()
        state = previous
        thread_seen = False
        completed = False
        errors = []
        started = time.monotonic()

        def consume(event):
            nonlocal state, thread_seen, completed
            if not isinstance(event, dict):
                return
            if event.get("type") == "thread.started":
                sid = event.get("thread_id")
                if not isinstance(sid, str) or not sid or (state and state["session_id"] != sid):
                    raise BackendError("Codex changed or omitted the session ID; refusing a new session", kind="session_mismatch", turn_dir=turn_dir)
                thread_seen = True
                state = dict(state or {}, session_id=sid, codex_home=str(self.home), work=str(self.work), model=self.model, reasoning_effort=self.effort, last_turn=turn_id)
                state.setdefault("created_at", _now())
                _write_json(self.state_path, state)
            if event.get("type") == "turn.completed":
                completed = True
                if isinstance(event.get("usage"), dict):
                    result["usage"].append(event["usage"])
            if event.get("type") in ("error", "turn.failed", "reader.error", "writer.error"):
                errors.append(event)

        def drain():
            while True:
                try:
                    consume(event_queue.get_nowait())
                except queue.Empty:
                    return

        try:
            with (turn_dir / "stderr.txt").open("w") as stderr:
                process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=stderr,
                                           text=True, encoding="utf-8", errors="replace", bufsize=1,
                                           cwd=self.work, env=self._environment(), start_new_session=True)
                result["pid"] = process.pid
                _write_json(turn_dir / "result.json", result)

                def read_events():
                    try:
                        with (turn_dir / "events.jsonl").open("w") as events:
                            for line in process.stdout:
                                events.write(line)
                                events.flush()
                                try:
                                    event_queue.put(json.loads(line))
                                except ValueError:
                                    continue
                    except Exception as exc:
                        event_queue.put({"type": "reader.error", "message": str(exc)})

                def write_prompt():
                    try:
                        process.stdin.write(prompt)
                        process.stdin.close()
                    except (BrokenPipeError, OSError, ValueError) as exc:
                        event_queue.put({"type": "writer.error", "message": str(exc)})

                reader = threading.Thread(target=read_events, name="codex-events", daemon=True)
                writer = threading.Thread(target=write_prompt, name="codex-prompt", daemon=True)
                reader.start()
                writer.start()
                while True:
                    drain()
                    if time.monotonic() - started >= timeout:
                        raise BackendError(f"Codex turn exceeded {timeout:g} seconds; resume the saved session", kind="timeout", turn_dir=turn_dir)
                    if process.poll() is not None:
                        reader.join(timeout=2)
                        writer.join(timeout=2)
                        drain()
                        if reader.is_alive() or writer.is_alive():
                            raise BackendError("Codex exited while its input or event stream remained open", kind="incomplete_turn", turn_dir=turn_dir)
                        break
                    try:
                        consume(event_queue.get(timeout=min(0.1, timeout)))
                    except queue.Empty:
                        pass
                result["returncode"] = process.returncode
                if process.returncode:
                    diagnostic=(turn_dir/'stderr.txt').read_text()
                    if previous and not thread_seen and 'list_turns is not supported yet' in diagnostic:
                        raise BackendError('Codex cannot resume this thread: list_turns unsupported',kind='resume_unavailable',turn_dir=turn_dir)
                    raise BackendError(f"Codex exited with code {process.returncode}; see {turn_dir / 'stderr.txt'}", kind="process_failed", turn_dir=turn_dir)
                if not thread_seen or not completed:
                    raise BackendError("Codex exited without thread.started and turn.completed events", kind="incomplete_turn", turn_dir=turn_dir)
                fatal_errors=[event for event in errors if not (
                    event.get('type')=='error' and str(event.get('message','')).startswith('Reconnecting...'))]
                if fatal_errors:
                    raise BackendError(f"Codex reported an error; see {turn_dir / 'events.jsonl'}", kind="event_error", turn_dir=turn_dir)
                if not answer_path.is_file():
                    raise BackendError("Codex produced no answer for this turn", kind="missing_answer", turn_dir=turn_dir)
                try:
                    answer = _json_answer(answer_path.read_text())
                except (ValueError, OSError) as exc:
                    raise BackendError(f"Invalid Codex final JSON: {exc}", kind="invalid_answer", turn_dir=turn_dir) from exc
                _write_json(turn_dir / "answer.json", answer)
                result["status"] = "completed"
                state["completed_turns"] = state.get("completed_turns", 0) + 1
                state["last_completed_at"] = _now()
                _write_json(self.state_path, state)
                return answer
        except BackendError as exc:
            result.update(status="backend_error", error_kind=exc.kind, error=str(exc))
            raise
        except (OSError, subprocess.SubprocessError) as exc:
            result.update(status="backend_error", error_kind="process_error", error=str(exc))
            raise BackendError(f"Cannot run Codex: {exc}", kind="process_error", turn_dir=turn_dir) from exc
        except BaseException as exc:
            result.update(status="cancelled", error=type(exc).__name__)
            raise
        finally:
            if process is not None and (result["status"] != "completed" or process.poll() is None):
                try:
                    _kill_process_group(process)
                except (OSError, subprocess.SubprocessError) as exc:
                    result["cleanup_error"] = str(exc)
            if reader is not None:
                reader.join(timeout=2)
            if writer is not None:
                writer.join(timeout=2)
            if process is not None:
                for stream in (process.stdin, process.stdout):
                    if stream is not None:
                        stream.close()
            # Preserve a session ID emitted immediately before timeout, but never
            # replace an established session with an unexpected one.
            try:
                drain()
            except BackendError as exc:
                result["late_event_error"] = str(exc)
            result.update(finished_at=_now(), elapsed_seconds=time.monotonic() - started, events_errors=errors)
            if state:
                result["session_id"] = state["session_id"]
            _write_json(turn_dir / "result.json", result)
            with (self.session_dir / "turns.jsonl").open("a") as ledger:
                ledger.write(json.dumps(result, ensure_ascii=False) + "\n")
