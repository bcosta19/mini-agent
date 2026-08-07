# Mini Local Document Agent

This repository is only for my personal study of how agents work.
It is a small Python agent in which a model can request tools:

1. The model requests `list_documents`.
2. The agent asks permission and lists available documents.
3. The model requests `read_document` for the files it wants to inspect.
4. The agent asks permission for each file and returns the approved contents.
5. The model produces a study summary.

The default provider is local Ollama. An API key enables the OpenAI-compatible
chat API, so the same agent can use a hosted model without putting the key in
the command history:

```bash
export MODEL_API_KEY="your-api-key"
export MODEL="gpt-4o-mini"
mini-agent ./examples --verbose
```

Configuration variables:

- `MODEL_API_KEY` (also `OPENAI_API_KEY`) selects the OpenAI-compatible API.
- `MODEL` or `LOCAL_MODEL` selects the model name.
- `MODEL_API_URL` or `OPENAI_BASE_URL` overrides the API base URL
  (default `https://api.openai.com/v1`).
- `MODEL_PROVIDER=ollama|openai` explicitly selects a provider.
- `MODEL_TIMEOUT` or `LOCAL_MODEL_TIMEOUT` sets the request timeout in seconds.

The equivalent command-line options are `--provider`, `--model`, `--api-key`,
and `--url`. API requests send the key as `Authorization: Bearer <key>`.

Use `--verbose` to visualize every model request, model answer, tool request,
permission check, and tool result. Terminal output is colorized automatically;
use `--color always` or `--color never` to override detection.

## Permissions and useful options

Every action (listing, reading, writing the summary, running a command) asks
for permission first. Answers:

- `s`/`sim`/`y`/`yes` approves that single action.
- `a` approves that action type for the rest of the session.
- Anything else (or EOF) denies it.

Useful flags:

- `--yes`/`-y` approves everything without asking (unsafe; for automation).
- `--no-summary` prints the summary without writing it to a file.
- `--max-rounds N` caps the tool-calling loop (default 8).
- `--include-hidden` scans hidden files/directories too.
- `--exclude PATTERN` skips matching paths (repeatable, glob syntax).
- `--version` prints the version.

Scans always skip `.git`, `.venv`, `__pycache__`, and `node_modules`.

Exit codes: `0` success, `2` operational error, `3` permission denied.

After each model run, the agent asks permission before writing the final
summary to `summary.md` in the current directory. Override the destination
with `--summary-file` (or `--output`):

```bash
.venv/bin/mini-agent ./documents --summary-file reports/study-summary.md
```

## Run

```bash
python3 -m venv .venv
.venv/bin/pip install -e .
.venv/bin/mini-agent ./examples --verbose --model llama3.2:latest
```

## Tests

Smoke tests exercise the tool loop with a fake model client (no network or
model server needed):

```bash
.venv/bin/python tests/test_tool_agent.py
```

## Interactive chat

Use `--chat` to keep the agent running and send multiple requests:

```bash
.venv/bin/mini-agent --chat \
  --provider openai \
  --url https://openrouter.ai/api/v1 \
  --model tencent/hy3:free
```

Then type requests such as:

```text
Você> scan and resume the ./examples files
```

The model can select a directory inside the workspace through the
`list_documents` tool. Type `exit`, `quit`, or press `Ctrl-D` to close the
chat. Each completed request asks permission before updating the summary file.

You will see events similar to:

```text
[agent] llm:request round=1 messages=2 tools=2
[agent] llm:answer:start
[agent] llm:answer I will inspect the available documents.
[agent] llm:answer:end
[agent] llm:tool-request name=list_documents arguments={}
[agent] llm:tool-result name=list_documents chars=...
[agent] llm:request round=2 messages=4 tools=2
[agent] llm:tool-request name=read_document arguments={'path': 'notes.md'}
```

Answer `s` (or `y`) to approve a tool action, `a` to always approve that
action type during the session, or anything else to deny it. Explicit commands
also require permission:

```bash
.venv/bin/mini-agent ./examples --list-only --command "pwd"
```
