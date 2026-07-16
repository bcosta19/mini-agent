"""Command-line entrypoint for the study agent."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Callable

from .agent import DocumentAgent, ReadPermissionDenied
from .commands import CommandPermissionDenied, CommandResult, CommandRunner
from .local_model import LocalModelClient, LocalModelError
from .tool_agent import ToolAgent

class SummaryWritePermissionDenied(RuntimeError):
    """Raised when the user does not approve writing the summary file."""


_RESET = "\033[0m"
_BOLD = "\033[1m"
_CYAN = "\033[36m"
_GREEN = "\033[32m"
_YELLOW = "\033[33m"
_BLUE = "\033[34m"
_MAGENTA = "\033[35m"
_RED = "\033[31m"
_BOLD_CYAN = "\033[1;36m"
_BOLD_GREEN = "\033[1;32m"
_TRACE_STYLES = (
    ("llm:request", _CYAN),
    ("llm:answer", _GREEN),
    ("llm:tool-request", _YELLOW),
    ("llm:tool-result", _BLUE),
    ("llm:final", _BOLD_GREEN),
    ("model:request", _CYAN),
    ("model:response", _GREEN),
    ("summary:permission-required", _MAGENTA),
    ("summary:approved", _GREEN),
    ("summary:denied", _RED),
    ("summary:file", _GREEN),
    ("tool:permission-required", _MAGENTA),
    ("read:permission-required", _MAGENTA),
    ("command:permission-required", _MAGENTA),
    ("tool:result", _BLUE),
    ("read:approved", _GREEN),
    ("command:done", _GREEN),
    ("tool:denied", _RED),
    ("read:denied", _RED),
    ("command:denied", _RED),
    ("scan:", _CYAN),
    ("chat:request", _CYAN),
    ("chat:response", _GREEN),
    ("chat:exit", _BOLD_CYAN),
    ("agent:", _BOLD_CYAN),
    ("command:", _YELLOW),
)


def _paint(text: str, code: str, *, enabled: bool) -> str:
    return f"{code}{text}{_RESET}" if enabled and text else text


def _colors_enabled(mode: str, stream) -> bool:
    if mode == "always":
        return True
    return mode == "auto" and "NO_COLOR" not in os.environ and stream.isatty()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mini-agent",
        description="List local text documents and summarize them with a configured model.",
    )
    parser.add_argument(
        "root",
        nargs="?",
        type=Path,
        default=Path("."),
        help="directory to scan recursively (default: current directory)",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="model name (default: MODEL or LOCAL_MODEL or llama3.2:latest)",
    )
    parser.add_argument(
        "--provider",
        choices=("auto", "ollama", "openai"),
        default=None,
        help="model provider (default: auto; API key selects openai)",
    )
    parser.add_argument(
        "--api-key",
        default=None,
        help="API key (default: MODEL_API_KEY, OPENAI_API_KEY, or LOCAL_MODEL_API_KEY)",
    )
    parser.add_argument(
        "--url",
        default=None,
        help="model base URL (default depends on provider)",
    )
    parser.add_argument(
        "--list-only",
        action="store_true",
        help="discover documents without contacting the model",
    )
    parser.add_argument(
        "--chat",
        action="store_true",
        help="start an interactive chat until exit, quit, or Ctrl-D",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="print machine-readable JSON instead of formatted output",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="print the agent's steps and tool activity to stderr",
    )
    parser.add_argument(
        "--color",
        choices=("auto", "always", "never"),
        default="auto",
        help="colorize terminal output (default: auto; respects NO_COLOR)",
    )
    parser.add_argument(
        "--summary-file",
        "--output",
        dest="summary_file",
        type=Path,
        default=Path("summary.md"),
        help="write the model summary here (default: summary.md; overwritten)",
    )
    parser.add_argument(
        "--command",
        action="append",
        default=[],
        metavar="COMMAND",
        help="run a command after permission approval; repeat for multiple commands",
    )
    parser.add_argument(
        "--command-cwd",
        default=None,
        help="working directory for approved commands (default: current directory)",
    )
    parser.add_argument(
        "--max-document-chars",
        type=int,
        default=12_000,
        help="maximum characters read from each document (default: 12000)",
    )
    parser.add_argument(
        "--max-prompt-chars",
        type=int,
        default=60_000,
        help="maximum characters sent to the model (default: 60000)",
    )
    return parser


def _trace(enabled: bool, *, color: bool = False):
    def emit(message: str) -> None:
        if enabled:
            style = next(
                (code for prefix, code in _TRACE_STYLES if message.startswith(prefix)),
                "",
            )
            rendered = _paint(f"[agent] {message}", style, enabled=color) if style else f"[agent] {message}"
            print(rendered, file=sys.stderr)

    return emit


def _ask_permission(action: str, *, color: bool = False) -> bool:
    """Ask on stderr/stdin and deny on EOF or any answer other than yes."""
    print(_paint("\nPERMISSION REQUIRED", _BOLD + _MAGENTA, enabled=color), file=sys.stderr)
    print(f"The agent wants to perform: {action}", file=sys.stderr)
    print("Approve? [y/N] ", end="", file=sys.stderr)
    try:
        answer = input()
    except EOFError:
        answer = ""
    approved = answer.strip().lower() in {"y", "yes"}
    status = "approved" if approved else "denied"
    status_color = _GREEN if approved else _RED
    print(
        f"[permission] {_paint(status, status_color, enabled=color)}",
        file=sys.stderr,
    )
    return approved


def _print_documents(documents: list, *, as_json: bool, color: bool = False) -> None:
    if as_json:
        return
    print(_paint(f"Documentos encontrados: {len(documents)}", _BOLD + _CYAN, enabled=color))
    for document in documents:
        truncated = " (truncado)" if document.truncated else ""
        print(
            f"- {_paint(document.path, _CYAN, enabled=color)} "
            f"[{document.bytes} bytes, {document.characters} chars]"
            f"{_paint(truncated, _YELLOW, enabled=color)}"
        )


def _print_commands(
    results: list[CommandResult], *, as_json: bool, color: bool = False
) -> None:
    if as_json or not results:
        return
    print(f"\n{_paint('Comandos executados:', _BOLD + _YELLOW, enabled=color)}")
    for result in results:
        status_color = _GREEN if result.returncode == 0 else _RED
        status = _paint(f"exit {result.returncode}", status_color, enabled=color)
        print(f"- {result.command} ({status})")
        if result.stdout:
            print(result.stdout.rstrip())
        if result.stderr:
            print(f"{_paint('[stderr]', _RED, enabled=color)} {result.stderr.rstrip()}")

def _chat_loop(
    model: LocalModelClient,
    args: argparse.Namespace,
    *,
    trace: Callable[[str], None],
    ask_permission: Callable[[str], bool],
    stdout_color: bool,
    stderr_color: bool,
) -> int:
    """Process user requests until an exit command or EOF."""
    history: list[tuple[str, str]] = []
    if not args.json:
        print(
            _paint(
                "Chat iniciado. Digite exit, quit ou Ctrl-D para encerrar.",
                _BOLD_CYAN,
                enabled=stdout_color,
            )
        )

    while True:
        try:
            prompt = "" if args.json else _paint("Você> ", _BOLD + _CYAN, enabled=stdout_color)
            request = input(prompt).strip()
        except (EOFError, KeyboardInterrupt):
            request = ""
            trace("chat:exit")
            if not args.json:
                print()
            break
        if not request:
            continue
        if request.casefold() in {"exit", "quit", "/exit", "/quit", ":q"}:
            trace("chat:exit")
            if not args.json:
                print(_paint("Chat encerrado.", _BOLD_CYAN, enabled=stdout_color))
            break

        trace(f"chat:request chars={len(request)}")
        effective_request = request
        if history:
            previous = "\n\n".join(
                f"Usuário: {user}\nAssistente: {answer}" for user, answer in history[-6:]
            )
            effective_request = (
                "Contexto da conversa anterior:\n"
                + previous
                + "\n\nNova solicitação do usuário:\n"
                + request
            )

        tool_agent = ToolAgent(
            model,
            args.root,
            max_chars_per_document=args.max_document_chars,
            trace=trace,
            ask_permission=ask_permission,
        )
        try:
            result = tool_agent.run(effective_request)
        except (FileNotFoundError, NotADirectoryError, OSError, ValueError, LocalModelError) as exc:
            print(_paint(f"Erro: {exc}", _RED, enabled=stderr_color), file=sys.stderr)
            continue

        try:
            _write_summary(
                result.summary,
                args.summary_file,
                ask_permission=ask_permission,
                trace=trace,
            )
        except SummaryWritePermissionDenied as exc:
            print(_paint(f"Permission denied: {exc}", _RED, enabled=stderr_color), file=sys.stderr)

        history.append((request, result.summary))
        trace(f"chat:response chars={len(result.summary)}")
        if args.json:
            print(_json_output(result.documents, result.summary, []))
        else:
            print(_paint("Assistente:", _BOLD + _GREEN, enabled=stdout_color))
            print(result.summary)

    return 0



def _write_summary(
    summary: str,
    path: Path,
    *,
    ask_permission: Callable[[str], bool],
    trace: Callable[[str], None],
) -> None:
    """Ask permission and persist the model's final summary as UTF-8 text."""
    action = f"write summary to {path}"
    trace(f"summary:permission-required action={action!r}")
    if not ask_permission(action):
        trace("summary:denied")
        raise SummaryWritePermissionDenied(f"write denied: {path}")
    trace("summary:approved")
    path.parent.mkdir(parents=True, exist_ok=True)
    content = summary.rstrip() + "\n"
    path.write_text(content, encoding="utf-8")
    trace(f"summary:file path={path} chars={len(summary)}")


def _json_output(documents: list, summary: str, commands: list[CommandResult]) -> str:
    return json.dumps(
        {
            "documents": [document.as_public_dict() for document in documents],
            "summary": summary,
            "commands": [result.as_public_dict() for result in commands],
        },
        ensure_ascii=False,
        indent=2,
    )

def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    stdout_color = _colors_enabled(args.color, sys.stdout)
    stderr_color = _colors_enabled(args.color, sys.stderr)
    trace = _trace(args.verbose, color=stderr_color)
    ask_permission = lambda action: _ask_permission(action, color=stderr_color)
    command_results: list[CommandResult] = []
    try:
        trace("agent:initialized")
        model = LocalModelClient.from_environment(
            args.model,
            api_key=args.api_key,
            base_url=args.url,
            provider=args.provider,
        )
        if args.chat:
            return _chat_loop(
                model,
                args,
                trace=trace,
                ask_permission=ask_permission,
                stdout_color=stdout_color,
                stderr_color=stderr_color,
            )
        if args.list_only:
            agent = DocumentAgent(
                model,
                max_chars_per_document=args.max_document_chars,
                max_prompt_chars=args.max_prompt_chars,
                trace=trace,
                ask_permission=ask_permission,
            )
            documents = agent.list_documents(args.root)
            summary = ""
        else:
            tool_agent = ToolAgent(
                model,
                args.root,
                max_chars_per_document=args.max_document_chars,
                trace=trace,
                ask_permission=ask_permission,
            )
            result = tool_agent.run()
            documents = result.documents
            summary = result.summary
        if not args.list_only:
            _write_summary(
                summary,
                args.summary_file,
                ask_permission=ask_permission,
                trace=trace,
            )
        runner = CommandRunner(ask_permission=ask_permission, trace=trace)
        for command in args.command:
            command_results.append(runner.run(command, cwd=args.command_cwd))

        if args.json:
            print(_json_output(documents, summary, command_results))
        else:
            _print_documents(documents, as_json=False, color=stdout_color)
            _print_commands(command_results, as_json=False, color=stdout_color)
            if not args.list_only:
                print(f"\n{_paint('Resumo:', _BOLD + _GREEN, enabled=stdout_color)}\n")
                print(summary)
        trace("agent:finished")
        return 0
    except (CommandPermissionDenied, ReadPermissionDenied, SummaryWritePermissionDenied) as exc:
        print(_paint(f"Permission denied: {exc}", _RED, enabled=stderr_color), file=sys.stderr)
        return 3
    except (FileNotFoundError, NotADirectoryError, OSError, ValueError, LocalModelError) as exc:
        print(_paint(f"Erro: {exc}", _RED, enabled=stderr_color), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
