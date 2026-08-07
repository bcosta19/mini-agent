"""Tool-calling loop for studying agent/tool interactions with local models."""

from __future__ import annotations

import ast
import fnmatch
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Iterable

from .local_model import LocalModelClient, LocalModelError

SUPPORTED_EXTENSIONS = frozenset({".txt", ".md", ".markdown", ".rst", ".json", ".csv"})
DEFAULT_EXCLUDED_DIRS = frozenset({".git", ".venv", "venv", "__pycache__", "node_modules"})


@dataclass(frozen=True)
class DocumentInfo:
    """Metadata and bounded text content for one document read by the agent."""

    path: str
    extension: str
    bytes: int
    characters: int
    content: str
    truncated: bool = False

    def as_public_dict(self) -> dict[str, object]:
        """Return metadata suitable for CLI/JSON output, without document text."""
        result = asdict(self)
        result.pop("content")
        return result


def scan_documents(
    root: Path,
    *,
    include_hidden: bool = False,
    exclude_patterns: Iterable[str] = (),
) -> list[dict[str, object]]:
    """Return metadata for supported documents below ``root`` without reading them.

    Hidden entries and common noise directories (``.git``, ``.venv``,
    ``__pycache__``, ``node_modules``) are skipped unless requested.
    ``exclude_patterns`` are glob patterns matched against the relative path.
    """
    patterns = list(exclude_patterns)
    entries: list[dict[str, object]] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(
            name
            for name in dirnames
            if name not in DEFAULT_EXCLUDED_DIRS
            and not name.endswith(".egg-info")
            and (include_hidden or not name.startswith("."))
        )
        base = Path(dirpath)
        for filename in sorted(filenames):
            if not include_hidden and filename.startswith("."):
                continue
            path = base / filename
            if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                continue
            relative = path.relative_to(root).as_posix()
            if any(fnmatch.fnmatch(relative, pattern) for pattern in patterns):
                continue
            entries.append(
                {
                    "path": relative,
                    "extension": path.suffix.lower(),
                    "bytes": path.stat().st_size,
                }
            )
    return entries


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
        ask_permission: Callable[[str, str], bool] | None = None,
        trace: Callable[[str], None] | None = None,
        max_chars_per_document: int = 12_000,
        max_rounds: int = 8,
        include_hidden: bool = False,
        exclude_patterns: Iterable[str] = (),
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
        self.include_hidden = include_hidden
        self.exclude_patterns = list(exclude_patterns)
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

    def _approved(self, action: str, category: str) -> bool:
        if self.ask_permission is None:
            return True
        return self.ask_permission(action, category)

    def _list_documents(
        self, arguments: dict[str, object] | None = None
    ) -> dict[str, object]:
        arguments = arguments or {}
        requested_directory = arguments.get("directory")
        target = self.workspace_root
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

        action = f"listar documentos em {target}"
        self.trace(f"tool:permission-required name=list_documents action={action!r}")
        if not self._approved(action, "list"):
            self.trace("tool:denied name=list_documents")
            return {"ok": False, "error": "permission denied for listing documents"}
        if not target.exists() or not target.is_dir():
            return {"ok": False, "error": f"not a directory: {target}"}

        prefix = ""
        if target != self.workspace_root:
            prefix = target.relative_to(self.workspace_root).as_posix() + "/"
        entries = scan_documents(
            target,
            include_hidden=self.include_hidden,
            exclude_patterns=self.exclude_patterns,
        )
        if prefix:
            for entry in entries:
                # Report paths relative to the workspace root so read_document
                # can resolve them unambiguously.
                entry["path"] = prefix + str(entry["path"])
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

        action = f"ler o documento {normalized_path}"
        self.trace(f"tool:permission-required name=read_document action={action!r}")
        if not self._approved(action, "read"):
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
                messages.append(self._tool_message(call, name, result))
                self.trace(
                    f"llm:tool-result name={name} chars={len(json.dumps(result, ensure_ascii=False))}"
                )

        raise LocalModelError(f"tool loop exceeded {self.max_rounds} rounds")
