"""Provider isolation: pipeline runs use the configured backend with no silent fallback."""

from __future__ import annotations
import hashlib, json, os, subprocess, tempfile
from pathlib import Path
class LLMError(RuntimeError):
    pass

ROOT = Path(__file__).resolve().parents[2]


def configuration(path=None):
    config = json.loads(
        Path(
            path or os.environ.get("EGO2SKILL_CONFIG", ROOT / "config/llm.json")
        ).read_text()
    )
    if config.get("provider", "codex") != "codex":
        raise LLMError("Main pipeline supports Codex only")
    if config.get("orchestration", {}).get("provider", "codex") != "codex":
        raise LLMError("Unsupported orchestration provider")
    if config.get("grasping", {}).get("provider", "codex") != "codex":
        raise LLMError("Unsupported grasping provider")
    config["provider"] = "codex"
    return config


def codex_command(config, output, images=()):
    return [
        config.get("binary", "codex"),
        "--strict-config",
        "--ask-for-approval",
        "never",
        "--sandbox",
        "read-only",
        "-c",
        "model_reasoning_effort=" + json.dumps(config.get("reasoning_effort", "low")),
        "-c",
        "service_tier=" + json.dumps(config.get("service_tier", "default")),
        "--model",
        config.get("model", "gpt-5"),
        "exec",
        "--ephemeral",
        "--ignore-user-config",
        "--ignore-rules",
        "--skip-git-repo-check",
        "--color",
        "never",
        "-C",
        str(ROOT),
        "-o",
        str(output),
        *sum((["--image", str(Path(p).resolve())] for p in images), []),
        "-",
    ]


def chat(prompt, images=(), provider=None, config=None):
    config = config or configuration()
    provider = provider or config.get("provider", "codex")
    if provider != "codex":
        raise LLMError("Unsupported provider: " + provider)
    c = config["codex"]
    runtime = Path(os.environ.get("TMPDIR", ROOT / "runs/tmp"))
    runtime.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        dir=runtime, prefix="ego2skill-codex-"
    ) as directory:
        output = Path(directory) / "answer.txt"
        env = os.environ.copy()
        if c.get("home"):
            env["CODEX_HOME"] = c["home"]
        if c.get("proxy"):
            env["EGO2SKILL_CODEX_PROXY"] = c["proxy"]
        process = subprocess.run(
            codex_command(c, output, images),
            input=(
                "Serve this single model inference request. Return only the requested final answer. "
                "Do not inspect repository files, run tools, or modify the workspace.\n\n"
                + prompt
            ),
            text=True,
            capture_output=True,
            env=env,
            timeout=c.get("timeout_seconds", 900),
        )
        if process.returncode or not output.exists():
            reason = next(
                (
                    label
                    for token, label in [
                        ("403", "HTTP 403: backend/proxy access rejected"),
                        ("401", "HTTP 401: authentication failed"),
                        ("429", "HTTP 429: rate/quota limit"),
                        ("Connection refused", "proxy connection refused"),
                    ]
                    if token in process.stderr
                ),
                "inspect Codex connectivity/configuration",
            )
            raise LLMError(
                f"Codex CLI failed (exit {process.returncode}; {reason}); no fallback attempted"
            )
        text = output.read_text().strip()
        if not text:
            raise LLMError("Empty Codex response")
    return dict(
        provider="codex",
        model=c.get("model", "gpt-5"),
        reasoning_effort=c.get("reasoning_effort", "low"),
        text=text,
    )


def json_answer(text):
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    result = json.loads(text)
    if not isinstance(result, dict):
        raise ValueError("Expected a JSON object")
    return result


def infer(prompt, images, output, provider=None, refresh=False):
    output = Path(output)
    config = configuration()
    effective = provider or config.get("provider", "codex")
    if effective != "codex": raise LLMError("Main pipeline requires Codex")
    pc = config[effective]
    fingerprint = hashlib.sha256(
        prompt.encode()
        + json.dumps(
            {k: v for k, v in pc.items() if k not in ["credentials_file", "home"]},
            sort_keys=True,
        ).encode()
        + b"".join(Path(p).read_bytes() for p in images)
    ).hexdigest()
    if output.exists() and not refresh:
        cached = json.loads(output.read_text())
        if (
            cached.get("fingerprint") == fingerprint
            and cached.get("provider") == effective
        ):
            return cached["answer"]
    response = chat(prompt, images, provider=effective, config=config)
    answer = json_answer(response["text"])
    response.update(fingerprint=fingerprint, answer=answer)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(response, ensure_ascii=False, indent=2) + "\n")
    return answer
