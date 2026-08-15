# Mini Local Document Agent

Este repositório contém um agente pequeno para estudar tool-calling com
documentos locais. A implementação foi migrada para Elixir e usa apenas a
biblioteca padrão do Erlang/OTP:

1. O modelo solicita `list_documents`.
2. O agente pede permissão e lista os documentos disponíveis.
3. O modelo solicita `read_document` para os arquivos que deseja analisar.
4. O agente pede permissão para cada leitura.
5. O modelo produz um resumo em português.

## Ambiente

As versões ficam fixadas em `.mise.toml`:

```bash
mise install
mise exec -- elixir --version
```

O projeto usa Elixir 1.18.4 com Erlang/OTP 27.3.4.3. O módulo `:json` do
OTP 27 substitui uma dependência externa de JSON.

## Uso

Para listar arquivos sem contatar o modelo:

```bash
mise exec -- mix escript.build
./mini-agent ./examples --list-only
```

Para usar Ollama localmente:

```bash
mise exec -- mix escript.build
./mini-agent ./examples --verbose --model llama3.2:latest
```

Uma chave de API seleciona o transporte OpenAI-compatible:

```bash
export MODEL_API_KEY="your-api-key"
export MODEL="gpt-4o-mini"
./mini-agent ./examples --verbose
```

Variáveis de configuração:

- `MODEL_API_KEY`, `OPENAI_API_KEY` ou `LOCAL_MODEL_API_KEY`: chave da API.
- `MODEL` ou `LOCAL_MODEL`: nome do modelo.
- `MODEL_API_URL` ou `OPENAI_BASE_URL`: URL base OpenAI-compatible.
- `LOCAL_MODEL_URL`: URL base do Ollama.
- `MODEL_PROVIDER=ollama|openai`: seleciona o transporte explicitamente.
- `MODEL_TIMEOUT` ou `LOCAL_MODEL_TIMEOUT`: timeout em segundos.

Opções úteis incluem `--yes`/`-y`, `--no-summary`, `--summary-file FILE`,
`--max-rounds N`, `--max-document-chars N`, `--include-hidden`,
`--exclude PATTERN`, `--json`, `--chat` e `--command COMMAND`.

Cada ação de listagem, leitura, escrita do resumo e execução de comando pede
permissão. `--yes` aprova tudo e deve ser usado apenas quando isso for
intencional. Comandos aprovados são executados sem shell.

## Testes

```bash
mise exec -- mix format --check-formatted
mise exec -- mix test
```

Os testes usam um fake model e não precisam de Ollama, API key ou rede.
