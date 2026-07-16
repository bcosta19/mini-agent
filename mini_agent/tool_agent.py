"""An Ollama tool-calling loop for studying agent/tool interactions."""

from __future__ import annotations

import ast
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .agent import DocumentInfo, SUPPORTED_EXTENSIONS
from .local_model import LocalModelClient, LocalModelError


@dataclass(frozen=True)
class ToolAgentResult:
    """The final answer and documents approved/read by the tool loop."""

    documents: list[DocumentInfo]
    summary: str


class ToolAgent:
    """Let the model request ``list_documents`` and ``read_document`` tools."""

    def __init__(
        self,
        model: LocalModelClient,
        root: Path,
        *,
        ask_permission: Callable[[str], bool] | None = None,
        trace: Callable[[str], None] | None = None,
        max_chars_per_document: int = 12_000,
        max_rounds: int = 8,
    ) -> None:
        if max_chars_per_document <= 0 or max_rounds <= 0:
            raise ValueError("tool-agent limits must be positive")
        self.model = model
        self.root = root
        self.workspace_root = root.resolve()
        self.ask_permission = ask_permission
        self.trace = trace or (lambda _message: None)
        self.max_chars_per_document = max_chars_per_document
        self.max_rounds = max_rounds
        self._documents: dict[str, DocumentInfo] = {}
        self._denied: set[str] = set()

    @property
    def tools(self) -> list[dict[str, object]]:
        """Native tool declarations supplied to the model."""
        return [
            {
                "type": "function",
                "function": {
                    "name": "list_documents",
                    "description": (
                        "List supported documents. Optionally provide a directory path "
                        "relative to the workspace; call this first."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "directory": {
                                "type": "string",
                                "description": (
                                    "Optional directory path to scan, such as ./examples"
                                ),
                            },
                        },
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "read_document",
                    "description": "Read one or more documents returned by list_documents.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {
                                "type": "string",
                                "description": "Relative path of one document",
                            },
                            "paths": {
                                "type": "array",
                                "items": {"type": "string"},
                                "description": "Relative paths when reading more than one document",
                            },
                        },
                    },
                },
            },
        ]

    def _approved(self, action: str) -> bool:
        if self.ask_permission is None:
            return True
        return self.ask_permission(action)

    def _list_documents(
        self, arguments: dict[str, object] | None = None
    ) -> dict[str, object]:
        arguments = arguments or {}
        requested_directory = arguments.get("directory")
        target = self.root
        if requested_directory is not None:
            if not isinstance(requested_directory, str) or not requested_directory.strip():
                return {"ok": False, "error": "directory must be a non-empty string"}
            candidate = Path(requested_directory).expanduser()
            if not candidate.is_absolute():
                candidate = self.workspace_root / candidate
            target = candidate.resolve()
            try:
                target.relative_to(self.workspace_root)
            except ValueError:
                return {"ok": False, "error": "directory must stay inside the workspace"}
            self.root = target

        action = f"list documents under {target}"
        self.trace(f"tool:permission-required name=list_documents action={action!r}")
        if not self._approved(action):
            self.trace("tool:denied name=list_documents")
            return {"ok": False, "error": "permission denied for listing documents"}
        if not target.exists() or not target.is_dir():
            return {"ok": False, "error": f"not a directory: {target}"}

        entries: list[dict[str, object]] = []
        for path in sorted(target.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                continue
            relative = path.relative_to(target).as_posix()
            entries.append(
                {
                    "path": relative,
                    "extension": path.suffix.lower(),
                    "bytes": path.stat().st_size,
                }
            )
        self.trace(f"tool:result name=list_documents count={len(entries)}")
        return {"ok": True, "documents": entries}

    def _safe_path(self, relative_path: str) -> tuple[Path, str] | None:
        root = self.root.resolve()
        candidate = (root / relative_path).resolve()
        try:
            candidate.relative_to(root)
        except ValueError:
            return None
        return candidate, candidate.relative_to(root).as_posix()

    def _read_document(self, arguments: dict[str, object]) -> dict[str, object]:
        paths = arguments.get("paths")
        if isinstance(paths, str):
            try:
                paths = json.loads(paths)
            except json.JSONDecodeError:
                try:
                    paths = ast.literal_eval(paths)
                except (SyntaxError, ValueError):
                    paths = None
        if isinstance(paths, list):
            results = [
                self._read_document({"path": path})
                for path in paths
                if isinstance(path, str)
            ]
            return {
                "ok": bool(results) and all(result.get("ok") for result in results),
                "documents": results,
            }
        relative_path = arguments.get("path") or arguments.get("document_path")
        if not isinstance(relative_path, str) or not relative_path.strip():
            return {"ok": False, "error": "path must be a non-empty string"}
        safe_path = self._safe_path(relative_path)
        if safe_path is None:
            return {"ok": False, "error": "path must stay inside the study directory"}
        path, normalized_path = safe_path
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            return {"ok": False, "error": "unsupported document extension"}

        action = f"read document {normalized_path}"
        self.trace(f"tool:permission-required name=read_document action={action!r}")
        if not self._approved(action):
            self.trace(f"tool:denied name=read_document path={normalized_path}")
            self._denied.add(normalized_path)
            return {"ok": False, "error": f"permission denied for {normalized_path}"}
        try:
            raw = path.read_bytes()
            text = raw.decode("utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            return {"ok": False, "error": f"could not read {normalized_path}: {exc}"}

        truncated = len(text) > self.max_chars_per_document
        content = text[: self.max_chars_per_document]
        document = DocumentInfo(
            path=normalized_path,
            extension=path.suffix.lower(),
            bytes=len(raw),
            characters=len(text),
            content=content,
            truncated=truncated,
        )
        self._documents[normalized_path] = document
        self.trace(
            f"tool:result name=read_document path={normalized_path} chars={len(text)}"
        )
        return {
            "ok": True,
            "path": normalized_path,
            "content": content,
            "truncated": truncated,
        }

    def _execute_tool(self, name: str, arguments: dict[str, object]) -> dict[str, object]:
        if name == "list_documents":
            return self._list_documents(arguments)
        if name == "read_document":
            return self._read_document(arguments)
        return {"ok": False, "error": f"unknown tool: {name}"}

    @staticmethod
    def _arguments(call: dict[str, object]) -> dict[str, object]:
        function = call.get("function")
        if not isinstance(function, dict):
            return {}
        arguments = function.get("arguments", {})
        if isinstance(arguments, str):
            try:
                parsed = json.loads(arguments)
            except json.JSONDecodeError:
                return {}
            return parsed if isinstance(parsed, dict) else {}
        return arguments if isinstance(arguments, dict) else {}

    def _tool_message(
        self,
        call: dict[str, object],
        name: str,
        result: dict[str, object],
    ) -> dict[str, object]:
        """Format tool output for the configured provider."""
        message: dict[str, object] = {
            "role": "tool",
            "content": json.dumps(result, ensure_ascii=False),
        }
        if getattr(self.model, "provider", "ollama") == "openai":
            call_id = call.get("id")
            if isinstance(call_id, str) and call_id:
                message["tool_call_id"] = call_id
        else:
            message["tool_name"] = name
        return message


    def run(self, request: str | None = None) -> ToolAgentResult:
        """Run one model request through the tool loop."""
        if not self.root.exists() or not self.root.is_dir():
            raise FileNotFoundError(f"document root does not exist: {self.root}")
        user_request = request or (
            f"Study directory: {self.root}\nList its documents and summarize their contents."
        )
        messages: list[dict[str, object]] = [
            {
                "role": "system",
                "content": (
                    "You are a study agent using tools. You MUST call list_documents first, "
                    "then call read_document for the useful files. The list_documents tool "
                    "accepts an optional directory path relative to the workspace. Do not "
                    "invent file names or document contents. After reading enough, answer in "
                    "Portuguese with a concise summary, main points, and concepts to review."
                ),
            },
            {
                "role": "user",
                "content": user_request,
            },
        ]

        listed_paths: set[str] = set()
        list_called = False
        for round_number in range(1, self.max_rounds + 1):
            self.trace(f"llm:request round={round_number} messages={len(messages)} tools=2")
            response = self.model.chat(messages, tools=self.tools)
            if response.content:
                self.trace("llm:answer:start")
                for line in response.content.splitlines() or [response.content]:
                    self.trace(f"llm:answer {line}")
                self.trace("llm:answer:end")
            calls = response.tool_calls
            if not calls:
                if not response.content:
                    raise LocalModelError("model returned neither a final answer nor a tool request")
                if not list_called:
                    self.trace("agent:reminder model must call list_documents first")
                    messages.append(
                        {
                            "role": "user",
                            "content": "Call list_documents before giving a final answer.",
                        }
                    )
                    continue
                remaining = sorted(listed_paths - set(self._documents) - self._denied)
                if remaining:
                    self.trace(
                        "agent:reminder model must read remaining documents "
                        f"paths={remaining}"
                    )
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                "You listed documents but have not read these paths: "
                                + ", ".join(remaining)
                                + ". Call read_document for each remaining path before answering."
                            ),
                        }
                    )
                    continue
                self.trace(f"llm:final chars={len(response.content)}")
                return ToolAgentResult(list(self._documents.values()), response.content)

            messages.append(response.raw_message)
            for call in calls:
                function = call.get("function")
                name = function.get("name") if isinstance(function, dict) else None
                if not isinstance(name, str):
                    result = {"ok": False, "error": "tool call had no function name"}
                    name = "unknown"
                else:
                    arguments = self._arguments(call)
                    self.trace(f"llm:tool-request name={name} arguments={arguments}")
                    if name == "list_documents":
                        list_called = True
                    result = self._execute_tool(name, arguments)
                    if name == "list_documents" and result.get("ok"):
                        entries = result.get("documents")
                        listed_paths = {
                            entry["path"]
                            for entry in entries
                            if isinstance(entry, dict) and isinstance(entry.get("path"), str)
                        } if isinstance(entries, list) else set()
                messages.append(self._tool_message(call, name, result))
                self.trace(
                    f"llm:tool-result name={name} chars={len(json.dumps(result, ensure_ascii=False))}"
                )

        raise LocalModelError(f"tool loop exceeded {self.max_rounds} rounds")
