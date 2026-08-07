"""Command-line entrypoint for the study agent."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Callable

from . import __version__
from .commands import CommandPermissionDenied, CommandResult, CommandRunner
from .local_model import LocalModelClient, LocalModelError
from .tool_agent import ToolAgent, scan_documents


class ListPermissionDenied(RuntimeError):
    """Raised when the user does not approve listing documents."""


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
        description="Lista documentos de texto locais e resume o conteúdo com um modelo configurado.",
    )
    parser.add_argument(
        "root",
        nargs="?",
        type=Path,
        default=Path("."),
        help="diretório para varrer recursivamente (padrão: diretório atual)",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="nome do modelo (padrão: MODEL ou LOCAL_MODEL ou llama3.2:latest)",
    )
    parser.add_argument(
        "--provider",
        choices=("auto", "ollama", "openai"),
        default=None,
        help="provedor do modelo (padrão: auto; uma chave de API seleciona openai)",
    )
    parser.add_argument(
        "--api-key",
        default=None,
        help="chave de API (padrão: MODEL_API_KEY, OPENAI_API_KEY ou LOCAL_MODEL_API_KEY)",
    )
    parser.add_argument(
        "--url",
        default=None,
        help="URL base do modelo (padrão depende do provedor)",
    )
    parser.add_argument(
        "--list-only",
        action="store_true",
        help="lista os documentos sem contatar o modelo e sem ler o conteúdo",
    )
    parser.add_argument(
        "--chat",
        action="store_true",
        help="inicia um chat interativo até exit, quit ou Ctrl-D",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="imprime JSON legível por máquina em vez de texto formatado",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="mostra os passos do agente e a atividade de ferramentas no stderr",
    )
    parser.add_argument(
        "--color",
        choices=("auto", "always", "never"),
        default="auto",
        help="colorir a saída do terminal (padrão: auto; respeita NO_COLOR)",
    )
    parser.add_argument(
        "--yes",
        "-y",
        action="store_true",
        help="aprova todas as ações sem perguntar (inseguro; útil para automação)",
    )
    parser.add_argument(
        "--no-summary",
        action="store_true",
        help="não grava o resumo em arquivo; apenas exibe na saída",
    )
    parser.add_argument(
        "--summary-file",
        "--output",
        dest="summary_file",
        type=Path,
        default=Path("summary.md"),
        help="grava o resumo do modelo neste arquivo (padrão: summary.md; sobrescrito)",
    )
    parser.add_argument(
        "--command",
        action="append",
        default=[],
        metavar="COMANDO",
        help="executa um comando após aprovação; repita para vários comandos",
    )
    parser.add_argument(
        "--command-cwd",
        default=None,
        help="diretório de trabalho dos comandos aprovados (padrão: diretório atual)",
    )
    parser.add_argument(
        "--max-document-chars",
        type=int,
        default=12_000,
        help="máximo de caracteres lidos de cada documento (padrão: 12000)",
    )
    parser.add_argument(
        "--max-rounds",
        type=int,
        default=8,
        help="máximo de rodadas do loop de ferramentas (padrão: 8)",
    )
    parser.add_argument(
        "--include-hidden",
        action="store_true",
        help="inclui arquivos e diretórios ocultos na varredura",
    )
    parser.add_argument(
        "--exclude",
        action="append",
        default=[],
        metavar="PADRÃO",
        help="ignora caminhos que casam com o padrão glob; repita para vários",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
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


class PermissionPrompter:
    """Deny-by-default prompts with per-category session memory and assume-yes.

    Answers: ``s``/``sim``/``y``/``yes`` approve once, ``a`` approves that
    action category for the rest of the session, anything else denies.
    """

    def __init__(self, *, color: bool = False, assume_yes: bool = False) -> None:
        self._color = color
        self._assume_yes = assume_yes
        self._always: set[str] = set()

    def __call__(self, action: str, category: str) -> bool:
        if self._assume_yes or category in self._always:
            return True
        print(_paint("\nPERMISSÃO NECESSÁRIA", _BOLD + _MAGENTA, enabled=self._color), file=sys.stderr)
        print(f"O agente deseja executar: {action}", file=sys.stderr)
        print("Aprovar? [s=sim, N=não, a=sempre nesta sessão] ", end="", file=sys.stderr)
        try:
            answer = input()
        except EOFError:
            answer = ""
        normalized = answer.strip().lower()
        if normalized in {"a", "sempre", "always"}:
            self._always.add(category)
            approved = True
        else:
            approved = normalized in {"s", "sim", "y", "yes"}
        status = "aprovado" if approved else "negado"
        status_color = _GREEN if approved else _RED
        print(
            f"[permissão] {_paint(status, status_color, enabled=self._color)}",
            file=sys.stderr,
        )
        return approved


def _print_documents(
    documents: list[dict[str, object]], *, title: str, color: bool = False
) -> None:
    print(_paint(f"{title}: {len(documents)}", _BOLD + _CYAN, enabled=color))
    for document in documents:
        truncated = " (truncado)" if document.get("truncated") else ""
        print(
            f"- {_paint(str(document['path']), _CYAN, enabled=color)} "
            f"[{document['bytes']} bytes]"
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
    ask_permission: Callable[[str, str], bool],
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
            max_rounds=args.max_rounds,
            include_hidden=args.include_hidden,
            exclude_patterns=args.exclude,
            trace=trace,
            ask_permission=ask_permission,
        )
        try:
            result = tool_agent.run(effective_request)
        except (FileNotFoundError, NotADirectoryError, OSError, ValueError, LocalModelError) as exc:
            print(_paint(f"Erro: {exc}", _RED, enabled=stderr_color), file=sys.stderr)
            continue

        if not args.no_summary:
            try:
                _write_summary(
                    result.summary,
                    args.summary_file,
                    ask_permission=ask_permission,
                    trace=trace,
                )
            except SummaryWritePermissionDenied as exc:
                print(_paint(f"Permissão negada: {exc}", _RED, enabled=stderr_color), file=sys.stderr)

        history.append((request, result.summary))
        trace(f"chat:response chars={len(result.summary)}")
        if args.json:
            print(_json_output(
                [doc.as_public_dict() for doc in result.documents], result.summary, []
            ))
        else:
            print(_paint("Assistente:", _BOLD + _GREEN, enabled=stdout_color))
            print(result.summary)

    return 0


def _write_summary(
    summary: str,
    path: Path,
    *,
    ask_permission: Callable[[str, str], bool],
    trace: Callable[[str], None],
) -> None:
    """Ask permission and persist the model's final summary as UTF-8 text."""
    action = f"gravar o resumo em {path}"
    trace(f"summary:permission-required action={action!r}")
    if not ask_permission(action, "summary"):
        trace("summary:denied")
        raise SummaryWritePermissionDenied(f"gravação negada: {path}")
    trace("summary:approved")
    path.parent.mkdir(parents=True, exist_ok=True)
    content = summary.rstrip() + "\n"
    path.write_text(content, encoding="utf-8")
    trace(f"summary:file path={path} chars={len(summary)}")


def _json_output(documents: list[dict[str, object]], summary: str, commands: list[CommandResult]) -> str:
    return json.dumps(
        {
            "documents": documents,
            "summary": summary,
            "commands": [result.as_public_dict() for result in commands],
        },
        ensure_ascii=False,
        indent=2,
    )


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.chat and args.command:
        parser.error("--chat não pode ser combinado com --command")
    if args.chat and args.list_only:
        parser.error("--chat não pode ser combinado com --list-only")
    stdout_color = _colors_enabled(args.color, sys.stdout)
    stderr_color = _colors_enabled(args.color, sys.stderr)
    trace = _trace(args.verbose, color=stderr_color)
    ask_permission = PermissionPrompter(color=stderr_color, assume_yes=args.yes)
    command_results: list[CommandResult] = []
    try:
        trace("agent:initialized")
        model = LocalModelClient.from_environment(
            args.model,
            api_key=args.api_key,
            base_url=args.url,
            provider=args.provider,
        )
        if not args.root.exists() or not args.root.is_dir():
            raise FileNotFoundError(f"diretório de documentos não existe: {args.root}")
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
            action = f"listar documentos em {args.root}"
            trace(f"read:permission-required action={action!r}")
            if not ask_permission(action, "list"):
                trace("read:denied")
                raise ListPermissionDenied(f"listagem negada: {args.root}")
            trace("read:approved")
            documents: list[dict[str, object]] = scan_documents(
                args.root,
                include_hidden=args.include_hidden,
                exclude_patterns=args.exclude,
            )
            trace(f"scan:done documents={len(documents)}")
            summary = ""
        else:
            tool_agent = ToolAgent(
                model,
                args.root,
                max_chars_per_document=args.max_document_chars,
                max_rounds=args.max_rounds,
                include_hidden=args.include_hidden,
                exclude_patterns=args.exclude,
                trace=trace,
                ask_permission=ask_permission,
            )
            result = tool_agent.run()
            documents = [doc.as_public_dict() for doc in result.documents]
            summary = result.summary
        if not args.list_only and not args.no_summary:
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
            title = "Documentos encontrados" if args.list_only else "Documentos lidos"
            _print_documents(documents, title=title, color=stdout_color)
            _print_commands(command_results, as_json=False, color=stdout_color)
            if not args.list_only:
                print(f"\n{_paint('Resumo:', _BOLD + _GREEN, enabled=stdout_color)}\n")
                print(summary)
        trace("agent:finished")
        return 0
    except (CommandPermissionDenied, ListPermissionDenied, SummaryWritePermissionDenied) as exc:
        print(_paint(f"Permissão negada: {exc}", _RED, enabled=stderr_color), file=sys.stderr)
        return 3
    except (FileNotFoundError, NotADirectoryError, OSError, ValueError, LocalModelError) as exc:
        print(_paint(f"Erro: {exc}", _RED, enabled=stderr_color), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
