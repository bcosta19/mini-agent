# Mini Local Document Agent

This repository is only for my personal study of how agents work.

It is a small Python agent that:

1. Lists local text documents.
2. Asks permission before reading the document directory and each document file.
3. Sends their contents to a local Ollama model.
4. Prints a study summary.
5. Shows its steps with `--verbose`.
6. Asks for permission before running any explicit command.

## Run

```bash
python3 -m venv .venv
.venv/bin/pip install -e .
.venv/bin/mini-agent ./documents --verbose
```

Choose a locally installed model if needed:

```bash
.venv/bin/mini-agent ./documents --model qwen2.5:0.5b
```

The agent does not run commands unless `--command` is provided, and every command requires approval:

```bash
.venv/bin/mini-agent ./documents --list-only --command "pwd"
```

Answer `y` to approve or anything else to deny.
