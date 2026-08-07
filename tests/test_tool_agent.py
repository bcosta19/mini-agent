"""Smoke tests for ToolAgent using a fake model client (no network).

Run standalone (no pytest needed):

    .venv/bin/python tests/test_tool_agent.py

Or with pytest, if installed:

    .venv/bin/python -m pytest tests/
"""

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from mini_agent.local_model import ChatResponse  # noqa: E402
from mini_agent.tool_agent import ToolAgent  # noqa: E402


def _tool_call(name: str, arguments: dict) -> dict:
    return {"function": {"name": name, "arguments": arguments}}


def _response(content: str = "", tool_calls: list | None = None) -> ChatResponse:
    calls = tool_calls or []
    message: dict = {"role": "assistant", "content": content}
    if calls:
        message["tool_calls"] = calls
    return ChatResponse(content=content, tool_calls=calls, raw_message=message)


class FakeModel:
    """Lists ./examples, reads the first listed path, then answers."""

    provider = "ollama"
    model = "fake"

    def __init__(self):
        self.round = 0
        self.listed_paths: list[str] = []

    def chat(self, messages, *, tools=None):
        self.round += 1
        if self.round == 1:
            call = _tool_call("list_documents", {"directory": "./examples"})
            return _response(tool_calls=[call])
        if self.round == 2:
            tool_msg = messages[-1]
            payload = json.loads(tool_msg["content"])
            self.listed_paths = [d["path"] for d in payload["documents"]]
            call = _tool_call("read_document", {"path": self.listed_paths[0]})
            return _response(tool_calls=[call])
        return _response(content="Resumo final em português.")


class LazyModel:
    """Answers prematurely once, then lists, reads, and answers."""

    provider = "ollama"
    model = "fake"

    def __init__(self):
        self.round = 0

    def chat(self, messages, *, tools=None):
        self.round += 1
        if self.round == 1:
            return _response(content="sem ferramentas")
        if self.round == 2:
            return _response(tool_calls=[_tool_call("list_documents", {})])
        if self.round == 3:
            call = _tool_call("read_document", {"path": "examples/readme.md"})
            return _response(tool_calls=[call])
        return _response(content="Resumo final em português.")


def _recorder(seen: list) -> object:
    def ask(action: str, category: str) -> bool:
        seen.append((action, category))
        return True

    return ask


def test_list_read_and_root_immutability():
    permissions_seen: list[tuple[str, str]] = []
    model = FakeModel()
    agent = ToolAgent(
        model, REPO_ROOT, ask_permission=_recorder(permissions_seen), max_rounds=5
    )
    result = agent.run()

    assert result.summary == "Resumo final em português.", result.summary
    assert model.listed_paths, "no paths listed"
    # Paths from a subdirectory listing must be workspace-relative...
    assert all(p.startswith("examples/") for p in model.listed_paths), model.listed_paths
    # ...so read_document can resolve them without mutating the root.
    assert len(result.documents) == 1, result.documents
    document = result.documents[0]
    assert document.path == model.listed_paths[0], (document.path, model.listed_paths)
    assert document.content, "document content empty"
    assert agent.root == REPO_ROOT, f"root mutated: {agent.root}"
    categories = {category for _, category in permissions_seen}
    assert categories == {"list", "read"}, categories


def test_reminder_when_answer_without_listing():
    model = LazyModel()
    agent = ToolAgent(model, REPO_ROOT, ask_permission=lambda a, c: True, max_rounds=6)
    result = agent.run()
    assert result.summary == "Resumo final em português."
    assert len(result.documents) == 1


def test_denied_reads_finish_without_documents():
    def deny_reads(action: str, category: str) -> bool:
        return category != "read"

    model = FakeModel()
    agent = ToolAgent(model, REPO_ROOT, ask_permission=deny_reads, max_rounds=5)
    result = agent.run()
    assert result.documents == [], result.documents


if __name__ == "__main__":
    tests = [
        test_list_read_and_root_immutability,
        test_reminder_when_answer_without_listing,
        test_denied_reads_finish_without_documents,
    ]
    for test in tests:
        test()
        print(f"ok: {test.__name__}")
    print(f"{len(tests)} tests passed")
