"""Small, explicit command tool with a deny-by-default permission prompt."""

from __future__ import annotations

import shlex
import subprocess
from dataclasses import asdict, dataclass
from typing import Callable


class CommandPermissionDenied(RuntimeError):
    """Raised when the user does not approve a command."""


@dataclass(frozen=True)
class CommandResult:
    """Captured result of an approved command."""

    command: str
    returncode: int
    stdout: str
    stderr: str
    approved: bool = True

    def as_public_dict(self) -> dict[str, object]:
        return asdict(self)


class CommandRunner:
    """Run only commands explicitly approved by a human."""

    def __init__(
        self,
        *,
        ask_permission: Callable[[str, str], bool],
        trace: Callable[[str], None] | None = None,
    ) -> None:
        self.ask_permission = ask_permission
        self.trace = trace or (lambda _message: None)

    def run(self, command: str, *, cwd: str | None = None) -> CommandResult:
        """Parse and run one command without a shell, after asking permission."""
        try:
            argv = shlex.split(command)
        except ValueError as exc:
            raise ValueError(f"invalid command quoting: {exc}") from exc
        if not argv:
            raise ValueError("command cannot be empty")

        self.trace(f"command:permission-required command={command!r}")
        if not self.ask_permission(command, "command"):
            self.trace("command:denied")
            raise CommandPermissionDenied(f"command denied: {command}")

        self.trace(f"command:start cwd={cwd or '.'}")
        completed = subprocess.run(
            argv,
            cwd=cwd,
            capture_output=True,
            text=True,
            check=False,
        )
        result = CommandResult(
            command=command,
            returncode=completed.returncode,
            stdout=completed.stdout,
            stderr=completed.stderr,
        )
        self.trace(
            f"command:done returncode={result.returncode} stdout_chars={len(result.stdout)} "
            f"stderr_chars={len(result.stderr)}"
        )
        return result
