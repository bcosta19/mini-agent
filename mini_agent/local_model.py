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
class ChatResponse:
    """Normalized Ollama chat response, including native tool calls."""

    content: str
    tool_calls: list[dict[str, object]]
    raw_message: dict[str, object]


@dataclass(frozen=True)
class LocalModelClient:
    """Call an Ollama-compatible ``/api/generate`` or ``/api/chat`` endpoint."""

    model: str = "llama3.2:latest"
    base_url: str = "http://127.0.0.1:11434"
    timeout: float = 120.0

    @classmethod
    def from_environment(cls, model: str | None = None) -> "LocalModelClient":
        """Build a client from ``LOCAL_MODEL_*`` variables."""
        base_url = os.getenv("LOCAL_MODEL_URL", "http://127.0.0.1:11434").rstrip("/")
        selected_model = model or os.getenv("LOCAL_MODEL", "llama3.2:latest")
        timeout = float(os.getenv("LOCAL_MODEL_TIMEOUT", "120"))
        return cls(model=selected_model, base_url=base_url, timeout=timeout)

    def _post(self, endpoint: str, payload: dict[str, object]) -> dict[str, object]:
        request = Request(
            f"{self.base_url}{endpoint}",
            data=json.dumps(payload).encode("utf-8"),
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
        if not isinstance(body, dict):
            raise LocalModelError("local model returned a non-object JSON response")
        return body

    def generate(self, prompt: str) -> str:
        """Generate a non-streaming answer from the local model."""
        body = self._post(
            "/api/generate",
            {"model": self.model, "prompt": prompt, "stream": False},
        )
        answer = body.get("response")
        if not isinstance(answer, str) or not answer.strip():
            raise LocalModelError("local model response did not contain text in 'response'")
        return answer.strip()

    def chat(
        self,
        messages: list[dict[str, object]],
        *,
        tools: list[dict[str, object]] | None = None,
    ) -> ChatResponse:
        """Send one native Ollama chat turn and return text/tool calls."""
        payload: dict[str, object] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
        }
        if tools:
            payload["tools"] = tools
        body = self._post("/api/chat", payload)
        message = body.get("message")
        if not isinstance(message, dict):
            raise LocalModelError("local model response did not contain a chat message")
        content = message.get("content", "")
        tool_calls = message.get("tool_calls", [])
        if not isinstance(content, str) or not isinstance(tool_calls, list):
            raise LocalModelError("local model returned an invalid chat message")
        return ChatResponse(
            content=content.strip(),
            tool_calls=[call for call in tool_calls if isinstance(call, dict)],
            raw_message=message,
        )
