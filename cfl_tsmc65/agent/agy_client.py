"""Antigravity CLI (`agy`) subprocess LLM client for headless Code-for-Layout synthesis."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from typing import Dict, List, Optional

from .deepseek_client import load_dotenv

DEFAULT_AGY_MODEL = "gemini-4-neon-high"

MODEL_ALIASES: Dict[str, str] = {
    "gemini neon high": "gemini-4-neon-high",
    "gemini 4 neon (high)": "gemini-4-neon-high",
    "gemini-neon-high": "gemini-4-neon-high",
    "gemini-4-neon-high": "gemini-4-neon-high",
    "gemini neon xhigh": "gemini-4-neon-xhigh",
    "gemini 4 neon (xhigh)": "gemini-4-neon-xhigh",
    "gemini-4-neon-xhigh": "gemini-4-neon-xhigh",
    "gemini neon medium": "gemini-4-neon-medium",
    "gemini 4 neon (medium)": "gemini-4-neon-medium",
    "gemini-4-neon-medium": "gemini-4-neon-medium",
    "gemini neon low": "gemini-4-neon-low",
    "gemini 4 neon (low)": "gemini-4-neon-low",
    "gemini-4-neon-low": "gemini-4-neon-low",
}


def normalize_agy_model(model: Optional[str]) -> str:
    """Resolve user-friendly display names or aliases into canonical `agy` model IDs."""
    raw = (model or "").strip()
    if not raw:
        return DEFAULT_AGY_MODEL
    key = raw.lower()
    return MODEL_ALIASES.get(key, raw)


def resolve_agy_bin(explicit_bin: Optional[str] = None) -> Path:
    """Locate the Antigravity CLI executable across explicit path, env, WSL/Windows paths, and PATH."""
    candidates: List[str] = []
    if explicit_bin:
        candidates.append(explicit_bin)
    env_bin = os.environ.get("AGY_BIN", "").strip()
    if env_bin:
        candidates.append(env_bin)
    candidates.extend(
        [
            "/mnt/c/Users/liuzhengqing/AppData/Local/agy/bin/agy.exe",
            r"C:\Users\liuzhengqing\AppData\Local\agy\bin\agy.exe",
        ]
    )
    for item in candidates:
        p = Path(item)
        if p.exists() and p.is_file():
            return p

    for cmd in ("agy", "agy.exe"):
        found = shutil.which(cmd)
        if found:
            return Path(found)

    raise FileNotFoundError(
        "Unable to locate `agy` CLI executable. Set AGY_BIN in .env or ensure `agy` is on PATH."
    )


def serialize_messages_for_print(messages: List[Dict[str, str]]) -> str:
    """Serialize multi-turn chat messages into a single tool-free `agy --print` prompt."""
    sections: List[str] = [
        "IMPORTANT EXECUTION RULE: Do NOT call any tools, do NOT read/write files, "
        "and do NOT run shell commands. Everything required is provided inline below. "
        "Reply directly with ONLY a single fenced ```python``` code block."
    ]
    for msg in messages:
        role = str(msg.get("role", "user")).strip().upper()
        content = str(msg.get("content", "")).strip()
        if not content:
            continue
        sections.append(f"=== {role} ===\n{content}")
    return "\n\n".join(sections) + "\n"


class AgyCliClient:
    """Invoke `agy --print` headlessly with `gemini-4-neon-high` in a trusted sandbox directory."""

    def __init__(
        self,
        model: Optional[str] = None,
        agy_bin: Optional[str] = None,
        timeout_s: int = 240,
        sandbox_dir: Optional[Path] = None,
    ) -> None:
        load_dotenv()
        env_model = os.environ.get("AGY_MODEL", DEFAULT_AGY_MODEL)
        self.model = normalize_agy_model(model or env_model)
        self.agy_bin = resolve_agy_bin(agy_bin)
        self.timeout_s = int(timeout_s)
        default_sandbox = Path(__file__).resolve().parents[2] / ".cache" / "agy_sandbox"
        self.sandbox_dir = Path(sandbox_dir) if sandbox_dir else default_sandbox
        self.sandbox_dir.mkdir(parents=True, exist_ok=True)

    def build_command(self, prompt: str) -> List[str]:
        """Build isolated non-interactive `agy` CLI invocation flags."""
        return [
            str(self.agy_bin),
            "--model",
            self.model,
            "--disable-slash-commands",
            "--settings",
            '{"title":{"enabled":false}}',
            "-p",
            prompt,
        ]

    def chat(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.2,
        max_tokens: int = 16384,
    ) -> str:
        """Run single non-interactive `agy -p` turn and return assistant stdout text."""
        _ = (temperature, max_tokens)  # Controlled by agy CLI model preset
        prompt = serialize_messages_for_print(messages)
        cmd = self.build_command(prompt)
        try:
            proc = subprocess.run(
                cmd,
                stdin=subprocess.DEVNULL,
                cwd=str(self.sandbox_dir),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=self.timeout_s,
            )
        except Exception as exc:
            raise RuntimeError(f"agy CLI invocation failed ({self.model}): {exc}") from exc

        stdout = (proc.stdout or "").strip()
        stderr = (proc.stderr or "").strip()
        if proc.returncode != 0 or not stdout:
            raise RuntimeError(
                f"agy CLI error (rc={proc.returncode}, model={self.model}): "
                f"stderr={stderr[:600]!r}, stdout={stdout[:600]!r}"
            )
        return proc.stdout
