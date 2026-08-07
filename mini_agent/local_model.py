"""Standard-library client for local Ollama and API-key model requests."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


class LocalModelError(RuntimeError):
    """Raised when the configured model cannot answer."""


@dataclass(frozen=True)
class ChatResponse:
    """Normalized chat response, including native tool calls."""

    content: str
    tool_calls: list[dict[str, object]]
    raw_message: dict[str, object]


@dataclass(frozen=True)
class LocalModelClient:
    """Call a local Ollama model or an OpenAI-compatible API."""

    model: str = "llama3.2:latest"
    base_url: str = "http://127.0.0.1:11434"
    timeout: float = 120.0
    api_key: str | None = None
    provider: str = "ollama"

    def __post_init__(self) -> None:
        if self.provider not in {"ollama", "openai"}:
            raise ValueError("provider must be 'ollama' or 'openai'")
        if not self.model.strip():
            raise ValueError("model cannot be empty")
        if self.timeout <= 0:
            raise ValueError("timeout must be positive")

    @classmethod
    def from_environment(
        cls,
        model: str | None = None,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        provider: str | None = None,
    ) -> "LocalModelClient":
        """Build a client from model/API environment variables.

        ``MODEL_API_KEY`` (or ``OPENAI_API_KEY``) selects the OpenAI-compatible
        transport. ``MODEL_API_URL`` and ``OPENAI_BASE_URL`` can override its
        endpoint. Existing ``LOCAL_MODEL_*`` variables continue to select the
        Ollama transport when no API key is configured.
        """
        selected_key = (
            api_key
            if api_key is not None
            else os.getenv("MODEL_API_KEY")
            or os.getenv("OPENAI_API_KEY")
            or os.getenv("LOCAL_MODEL_API_KEY")
        )
        selected_provider = (
            provider
            if provider and provider != "auto"
            else os.getenv("MODEL_PROVIDER")
            or ("openai" if selected_key else "ollama")
        )
        if selected_provider == "openai":
            selected_url = (
                base_url
                or os.getenv("MODEL_API_URL")
                or os.getenv("OPENAI_BASE_URL")
                or "https://api.openai.com/v1"
            )
        else:
            selected_url = base_url or os.getenv("LOCAL_MODEL_URL", "http://127.0.0.1:11434")
        selected_model = model or os.getenv("MODEL") or os.getenv("LOCAL_MODEL", "llama3.2:latest")
        raw_timeout = os.getenv("MODEL_TIMEOUT") or os.getenv("LOCAL_MODEL_TIMEOUT", "120")
        try:
            timeout = float(raw_timeout)
        except ValueError as exc:
            raise ValueError(
                f"valor inválido para MODEL_TIMEOUT: {raw_timeout!r}"
            ) from exc
        return cls(
            model=selected_model,
            base_url=selected_url.rstrip("/"),
            timeout=timeout,
            api_key=selected_key,
            provider=selected_provider,
        )

    def _post(self, endpoint: str, payload: dict[str, object]) -> dict[str, object]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = Request(
            f"{self.base_url}{endpoint}",
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urlopen(request, timeout=self.timeout) as response:
                body = json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace").strip()
            raise LocalModelError(
                f"model returned HTTP {exc.code}: {detail or exc.reason}"
            ) from exc
        except (URLError, TimeoutError, OSError) as exc:
            raise LocalModelError(
                f"could not reach model at {self.base_url}: {exc}"
            ) from exc
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise LocalModelError("model returned invalid JSON") from exc
        if not isinstance(body, dict):
            raise LocalModelError("model returned a non-object JSON response")
        return body

    def generate(self, prompt: str) -> str:
        """Generate a non-streaming answer from the configured model."""
        if self.provider == "openai":
            return self._content(
                self.chat([{"role": "user", "content": prompt}])
            )
        body = self._post(
            "/api/generate",
            {"model": self.model, "prompt": prompt, "stream": False},
        )
        answer = body.get("response")
        if not isinstance(answer, str) or not answer.strip():
            raise LocalModelError("model response did not contain text in 'response'")
        return answer.strip()

    def chat(
        self,
        messages: list[dict[str, object]],
        *,
        tools: list[dict[str, object]] | None = None,
    ) -> ChatResponse:
        """Send one chat turn and return normalized text/tool calls."""
        if self.provider == "openai":
            payload: dict[str, object] = {
                "model": self.model,
                "messages": messages,
                "stream": False,
            }
            if tools:
                payload["tools"] = tools
            body = self._post("/chat/completions", payload)
            choices = body.get("choices")
            if not isinstance(choices, list) or not choices:
                raise LocalModelError("API response did not contain a chat choice")
            choice = choices[0]
            message = choice.get("message") if isinstance(choice, dict) else None
            if not isinstance(message, dict):
                raise LocalModelError("API response did not contain a chat message")
            content = message.get("content", "")
            tool_calls = message.get("tool_calls", [])
            if content is None:
                content = ""
            if not isinstance(content, str) or not isinstance(tool_calls, list):
                raise LocalModelError("API returned an invalid chat message")
            return ChatResponse(
                content=content.strip(),
                tool_calls=[call for call in tool_calls if isinstance(call, dict)],
                raw_message=message,
            )

        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
        }
        if tools:
            payload["tools"] = tools
        body = self._post("/api/chat", payload)
        message = body.get("message")
        if not isinstance(message, dict):
            raise LocalModelError("model response did not contain a chat message")
        content = message.get("content", "")
        tool_calls = message.get("tool_calls", [])
        if not isinstance(content, str) or not isinstance(tool_calls, list):
            raise LocalModelError("model returned an invalid chat message")
        return ChatResponse(
            content=content.strip(),
            tool_calls=[call for call in tool_calls if isinstance(call, dict)],
            raw_message=message,
        )

    @staticmethod
    def _content(response: ChatResponse) -> str:
        if not response.content:
            raise LocalModelError("model response did not contain text")
        return response.content
