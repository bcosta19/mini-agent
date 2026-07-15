"""Document discovery and prompt orchestration."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Callable, Iterable

from .local_model import LocalModelClient

SUPPORTED_EXTENSIONS = frozenset({".txt", ".md", ".markdown", ".rst", ".json", ".csv"})


class ReadPermissionDenied(RuntimeError):
    """Raised when the user does not approve reading local documents."""


@dataclass(frozen=True)
class DocumentInfo:
    """Metadata and bounded text content for one discovered document."""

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


class DocumentAgent:
    """List local text documents and ask a local model for a combined summary."""

    def __init__(
        self,
        model: LocalModelClient,
        *,
        extensions: Iterable[str] = SUPPORTED_EXTENSIONS,
        max_chars_per_document: int = 12_000,
        max_prompt_chars: int = 60_000,
        trace: Callable[[str], None] | None = None,
        ask_permission: Callable[[str], bool] | None = None,
    ) -> None:
        if max_chars_per_document <= 0 or max_prompt_chars <= 0:
            raise ValueError("character limits must be positive")
        self.model = model
        self.extensions = frozenset(
            extension.lower() if extension.startswith(".") else f".{extension.lower()}"
            for extension in extensions
        )
        self.max_chars_per_document = max_chars_per_document
        self.max_prompt_chars = max_prompt_chars
        self.trace = trace or (lambda _message: None)
        self.ask_permission = ask_permission

    def list_documents(self, root: Path) -> list[DocumentInfo]:
        """Recursively discover readable UTF-8 documents below ``root``."""
        self.trace(f"scan:start root={root}")
        action = f"read documents under {root}"
        self.trace(f"read:permission-required action={action!r}")
        if self.ask_permission is not None and not self.ask_permission(action):
            self.trace("read:denied")
            raise ReadPermissionDenied(f"read denied: {root}")
        self.trace("read:approved")
        if not root.exists():
            raise FileNotFoundError(f"document root does not exist: {root}")

        documents: list[DocumentInfo] = []
        skipped = 0
        for path in sorted(root.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in self.extensions:
                continue
            relative_path = path.relative_to(root).as_posix()
            action = f"read document {relative_path}"
            self.trace(f"read:permission-required action={action!r}")
            if self.ask_permission is not None and not self.ask_permission(action):
                skipped += 1
                self.trace(f"read:denied path={relative_path}")
                continue
            self.trace(f"read:approved path={relative_path}")
            try:
                raw = path.read_bytes()
                text = raw.decode("utf-8")
            except (OSError, UnicodeDecodeError):
                skipped += 1
                self.trace(f"scan:skip unreadable={path}")
                continue
            truncated = len(text) > self.max_chars_per_document
            content = text[: self.max_chars_per_document]
            document = DocumentInfo(
                path=path.relative_to(root).as_posix(),
                extension=path.suffix.lower(),
                bytes=len(raw),
                characters=len(text),
                content=content,
                truncated=truncated,
            )
            documents.append(document)
            suffix = " truncated=true" if truncated else ""
            self.trace(
                f"scan:document path={document.path} chars={document.characters}{suffix}"
            )
        self.trace(f"scan:done documents={len(documents)} skipped={skipped}")
        return documents

    def build_prompt(self, documents: list[DocumentInfo]) -> str:
        """Create a bounded, explicit prompt that keeps file boundaries visible."""
        if not documents:
            return (
                "Você é um assistente de estudo. Não há documentos para resumir. "
                "Responda exatamente: Nenhum documento encontrado."
            )

        sections: list[str] = []
        used = 0
        for document in documents:
            marker = f"\n\n--- DOCUMENTO: {document.path} ---\n"
            suffix = "\n[conteúdo truncado]" if document.truncated else ""
            section = f"{marker}{document.content}{suffix}"
            remaining = self.max_prompt_chars - used
            if remaining <= 0:
                break
            sections.append(section[:remaining])
            used += len(section)

        return (
            "Você é um assistente de estudo. Analise os documentos abaixo e responda em português, "
            "sem inventar fatos. Produza um resumo curto e útil com: (1) ideia central, "
            "(2) pontos principais em tópicos, (3) dúvidas ou conceitos para revisar. "
            "Mencione o nome do documento quando fizer uma afirmação específica.\n"
            + "".join(sections)
        )

    def summarize(self, documents: list[DocumentInfo]) -> str:
        """Ask the configured local model to summarize the discovered documents."""
        prompt = self.build_prompt(documents)
        self.trace(f"model:request model={self.model.model} prompt_chars={len(prompt)}")
        summary = self.model.generate(prompt)
        self.trace(f"model:response chars={len(summary)}")
        return summary

    def run(self, root: Path) -> tuple[list[DocumentInfo], str]:
        """Execute the two agent steps: list, then summarize."""
        self.trace("agent:start")
        documents = self.list_documents(root)
        summary = self.summarize(documents)
        self.trace("agent:done")
        return documents, summary

    @staticmethod
    def json_result(documents: list[DocumentInfo], summary: str) -> str:
        """Serialize a stable machine-readable result."""
        return json.dumps(
            {"documents": [doc.as_public_dict() for doc in documents], "summary": summary},
            ensure_ascii=False,
            indent=2,
        )
