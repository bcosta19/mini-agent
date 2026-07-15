# Mini Local Document Agent

This repository is only for my personal study of how agents work.

It is a small Python agent in which the local LLM can request tools:

1. The LLM requests `list_documents`.
2. The agent asks permission and lists available documents.
3. The LLM requests `read_document` for the files it wants to inspect.
4. The agent asks permission for each file and returns the approved contents.
5. The LLM produces a study summary.

Use `--verbose` to visualize every LLM request, model answer, tool request, permission check, and tool result.

## Run

```bash
python3 -m venv .venv
.venv/bin/pip install -e .
.venv/bin/mini-agent ./documents --verbose --model llama3.2:latest
```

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

Answer `y` to approve a tool action or anything else to deny it. Explicit commands also require permission:

```bash
.venv/bin/mini-agent ./documents --list-only --command "pwd"
```
