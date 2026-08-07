"""Study implementation of a local-model document agent."""

from .commands import CommandPermissionDenied, CommandResult, CommandRunner
from .local_model import ChatResponse, LocalModelClient
from .tool_agent import (
    SUPPORTED_EXTENSIONS,
    DocumentInfo,
    ToolAgent,
    ToolAgentResult,
    scan_documents,
)

__version__ = "0.1.0"

__all__ = [
    "ChatResponse",
    "CommandPermissionDenied",
    "CommandResult",
    "CommandRunner",
    "DocumentInfo",
    "LocalModelClient",
    "SUPPORTED_EXTENSIONS",
    "ToolAgent",
    "ToolAgentResult",
    "__version__",
    "scan_documents",
]
