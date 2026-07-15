"""Minimal Ollama-compatible HTTP client using only the standard library."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


class LocalModelError(RuntimeError):
    """Raised when the configured local model cannot answer."""


@dataclass(frozen=True)
class LocalModelClient:
    """Call an Ollama-compatible ``/api/generate`` endpoint."""

    model: str = "llama3.2:3b"
    base_url: str = "http://127.0.0.1:11434"
    timeout: float = 120.0

    @classmethod
    def from_environment(cls, model: str | None = None) -> "LocalModelClient":
        """Build a client from ``LOCAL_MODEL_*`` variables."""
        base_url = os.getenv("LOCAL_MODEL_URL", "http://127.0.0.1:11434").rstrip("/")
        selected_model = model or os.getenv("LOCAL_MODEL", "llama3.2:3b")
        timeout = float(os.getenv("LOCAL_MODEL_TIMEOUT", "120"))
        return cls(model=selected_model, base_url=base_url, timeout=timeout)

    def generate(self, prompt: str) -> str:
        """Generate a non-streaming answer from the local model."""
        payload = json.dumps(
            {"model": self.model, "prompt": prompt, "stream": False}
        ).encode("utf-8")
        request = Request(
            f"{self.base_url}/api/generate",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urlopen(request, timeout=self.timeout) as response:
                body = json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace").strip()
            raise LocalModelError(
                f"local model returned HTTP {exc.code}: {detail or exc.reason}"
            ) from exc
        except (URLError, TimeoutError, OSError) as exc:
            raise LocalModelError(
                f"could not reach local model at {self.base_url}: {exc}"
            ) from exc
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise LocalModelError("local model returned invalid JSON") from exc

        answer = body.get("response")
        if not isinstance(answer, str) or not answer.strip():
            raise LocalModelError("local model response did not contain text in 'response'")
        return answer.strip()
