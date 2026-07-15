"""Command-line entrypoint for the study agent."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .agent import DocumentAgent, ReadPermissionDenied
from .commands import CommandPermissionDenied, CommandResult, CommandRunner
from .local_model import LocalModelClient, LocalModelError
from .tool_agent import ToolAgent


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mini-agent",
        description="List local text documents and summarize them with Ollama.",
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
        help="local model name (default: LOCAL_MODEL or llama3.2:latest)",
    )
    parser.add_argument(
        "--url",
        default=None,
        help="Ollama base URL (default: LOCAL_MODEL_URL or http://127.0.0.1:11434)",
    )
    parser.add_argument(
        "--list-only",
        action="store_true",
        help="discover documents without contacting the model",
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


def _trace(enabled: bool):
    def emit(message: str) -> None:
        if enabled:
            print(f"[agent] {message}", file=sys.stderr)

    return emit


def _ask_permission(action: str) -> bool:
    """Ask on stderr/stdin and deny on EOF or any answer other than yes."""
    print("\nPERMISSION REQUIRED", file=sys.stderr)
    print(f"The agent wants to perform: {action}", file=sys.stderr)
    print("Approve? [y/N] ", end="", file=sys.stderr)
    try:
        answer = input()
    except EOFError:
        answer = ""
    approved = answer.strip().lower() in {"y", "yes"}
    print(f"[permission] {'approved' if approved else 'denied'}", file=sys.stderr)
    return approved


def _print_documents(documents: list, *, as_json: bool) -> None:
    if as_json:
        return
    print(f"Documentos encontrados: {len(documents)}")
    for document in documents:
        truncated = " (truncado)" if document.truncated else ""
        print(
            f"- {document.path} "
            f"[{document.bytes} bytes, {document.characters} chars]{truncated}"
        )


def _print_commands(results: list[CommandResult], *, as_json: bool) -> None:
    if as_json or not results:
        return
    print("\nComandos executados:")
    for result in results:
        print(f"- {result.command} (exit {result.returncode})")
        if result.stdout:
            print(result.stdout.rstrip())
        if result.stderr:
            print(f"[stderr] {result.stderr.rstrip()}")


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
    trace = _trace(args.verbose)
    command_results: list[CommandResult] = []
    try:
        trace("agent:initialized")
        model = LocalModelClient.from_environment(args.model)
        if args.url:
            model = LocalModelClient(
                model=model.model, base_url=args.url.rstrip("/"), timeout=model.timeout
            )
        if args.list_only:
            agent = DocumentAgent(
                model,
                max_chars_per_document=args.max_document_chars,
                max_prompt_chars=args.max_prompt_chars,
                trace=trace,
                ask_permission=_ask_permission,
            )
            documents = agent.list_documents(args.root)
            summary = ""
        else:
            tool_agent = ToolAgent(
                model,
                args.root,
                max_chars_per_document=args.max_document_chars,
                trace=trace,
                ask_permission=_ask_permission,
            )
            result = tool_agent.run()
            documents = result.documents
            summary = result.summary
        runner = CommandRunner(ask_permission=_ask_permission, trace=trace)
        for command in args.command:
            command_results.append(runner.run(command, cwd=args.command_cwd))

        if args.json:
            print(_json_output(documents, summary, command_results))
        else:
            _print_documents(documents, as_json=False)
            _print_commands(command_results, as_json=False)
            if not args.list_only:
                print("\nResumo:\n")
                print(summary)
        trace("agent:finished")
        return 0
    except (CommandPermissionDenied, ReadPermissionDenied) as exc:
        print(f"Permission denied: {exc}", file=sys.stderr)
        return 3
    except (FileNotFoundError, NotADirectoryError, OSError, ValueError, LocalModelError) as exc:
        print(f"Erro: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
