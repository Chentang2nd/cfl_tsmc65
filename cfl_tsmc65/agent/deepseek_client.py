"""Zero-dependency DeepSeek API client (bypasses broken WSL local proxy via ProxyHandler({}))."""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional


def load_dotenv(env_path: Optional[Path] = None) -> Dict[str, str]:
    """Load key=value pairs from project .env if present."""
    p = Path(env_path) if env_path else Path(__file__).resolve().parents[2] / ".env"
    loaded: Dict[str, str] = {}
    if not p.exists():
        return loaded
    for raw in p.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip().strip('"').strip("'")
        loaded[k] = v
        os.environ.setdefault(k, v)
    return loaded


def extract_python_code(text: str) -> str:
    """Extract Python script from markdown fenced block or raw text."""
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        # Prefer the longest code block
        return max(blocks, key=len).strip() + "\n"
    return text.strip() + "\n"


class DeepSeekClient:
    """HTTP client for DeepSeek chat completions using direct connection (no stale proxy)."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout_s: int = 180,
    ) -> None:
        load_dotenv()
        self.api_key = api_key or os.environ.get("DEEPSEEK_API_KEY", "")
        self.model = model or os.environ.get("DEEPSEEK_MODEL", "deepseek-v4-pro")
        self.base_url = (base_url or os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")).rstrip("/")
        self.timeout_s = timeout_s
        if not self.api_key:
            raise RuntimeError("DEEPSEEK_API_KEY is not configured in .env or environment.")
        # Direct opener ignoring http_proxy/https_proxy inside WSL2
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def chat(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.2,
        max_tokens: int = 16384,
    ) -> str:
        url = f"{self.base_url}/chat/completions"
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        try:
            with self._opener.open(req, timeout=self.timeout_s) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"DeepSeek API HTTP {exc.code}: {err_body}") from exc
        except Exception as exc:
            raise RuntimeError(f"DeepSeek API request failed: {exc}") from exc

        choices = body.get("choices") or []
        if not choices:
            raise RuntimeError(f"DeepSeek API returned empty choices: {body}")
        msg = choices[0]["message"]
        content = str(msg.get("content") or "")
        if not content.strip() and msg.get("reasoning_content"):
            content = str(msg["reasoning_content"])
        return content
