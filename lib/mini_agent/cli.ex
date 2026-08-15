defmodule MiniAgent.CLI do
  @moduledoc "Command-line interface for the Mini Agent."

  alias MiniAgent.{CommandRunner, Documents, LocalModel, Permission, ToolAgent}

  @styles %{
    "llm:request" => :cyan,
    "llm:answer" => :green,
    "llm:tool-request" => :yellow,
    "llm:tool-result" => :blue,
    "llm:final" => :green,
    "model:request" => :cyan,
    "model:response" => :green,
    "summary:permission-required" => :magenta,
    "summary:approved" => :green,
    "summary:denied" => :red,
    "summary:file" => :green,
    "tool:permission-required" => :magenta,
    "read:permission-required" => :magenta,
    "command:permission-required" => :magenta,
    "tool:result" => :blue,
    "read:approved" => :green,
    "command:done" => :green,
    "tool:denied" => :red,
    "read:denied" => :red,
    "command:denied" => :red,
    "scan:" => :cyan,
    "chat:request" => :cyan,
    "chat:response" => :green,
    "chat:exit" => :cyan,
    "agent:" => :cyan,
    "command:" => :yellow
  }

  def main(args \\ System.argv()), do: run(args)

  def run(args) do
    case parse(args) do
      {:ok, opts} ->
        execute(opts)

      {:error, message} ->
        IO.puts(:stderr, "Erro: #{message}")
        2
    end
  end

  defp parse(args) do
    switches = [
      model: :string,
      provider: :string,
      api_key: :string,
      url: :string,
      list_only: :boolean,
      chat: :boolean,
      json: :boolean,
      verbose: :boolean,
      color: :string,
      yes: :boolean,
      no_summary: :boolean,
      summary_file: :string,
      command_cwd: :string,
      max_document_chars: :integer,
      max_rounds: :integer,
      include_hidden: :boolean,
      version: :boolean,
      help: :boolean
    ]

    aliases = [v: :verbose, y: :yes]

    try do
      case extract_repeated_options(args) do
        {:ok, {commands, excludes, parse_args}} ->
          case OptionParser.parse(parse_args, strict: switches, aliases: aliases) do
            {opts, [root | rest], []} when rest == [] ->
              {:ok, normalize_options(opts, root, commands, excludes)}

            {opts, [], []} ->
              {:ok, normalize_options(opts, ".", commands, excludes)}

            {_opts, _rest, errors} ->
              {:error, Enum.map_join(errors, "; ", &format_option_error/1)}
          end

        {:error, message} ->
          {:error, message}
      end
    rescue
      error in [OptionParser.ParseError] -> {:error, Exception.message(error)}
    end
  end

  defp normalize_options(opts, root, commands, excludes) do
    opts =
      opts
      |> Map.new()
      |> Map.put(:command, commands)
      |> Map.put(:exclude, excludes)

    if Map.get(opts, :version, false),
      do: %{opts: opts, root: root, version: true},
      else: %{opts: opts, root: root, version: false}
  end

  defp format_option_error({option, value, reason}),
    do: "#{option} #{value}#{if reason, do: ": #{reason}", else: ""}"

  defp format_option_error({option, value}), do: "#{option} #{value || ""}"

  defp extract_repeated_options(args, commands \\ [], excludes \\ [], kept \\ [])

  defp extract_repeated_options([], commands, excludes, kept),
    do: {:ok, {Enum.reverse(commands), Enum.reverse(excludes), Enum.reverse(kept)}}

  defp extract_repeated_options(["--command" | rest], commands, excludes, kept) do
    case rest do
      [value | tail] -> extract_repeated_options(tail, [value | commands], excludes, kept)
      [] -> {:error, "--command precisa de um valor"}
    end
  end

  defp extract_repeated_options(["--exclude" | rest], commands, excludes, kept) do
    case rest do
      [value | tail] -> extract_repeated_options(tail, commands, [value | excludes], kept)
      [] -> {:error, "--exclude precisa de um valor"}
    end
  end

  defp extract_repeated_options([arg | rest], commands, excludes, kept) do
    cond do
      arg == "--output" ->
        extract_repeated_options(rest, commands, excludes, ["--summary-file" | kept])

      String.starts_with?(arg, "--output=") ->
        extract_repeated_options(
          rest,
          commands,
          excludes,
          ["--summary-file=" <> String.replace_prefix(arg, "--output=", "") | kept]
        )

      String.starts_with?(arg, "--command=") ->
        extract_repeated_options(
          rest,
          [String.replace_prefix(arg, "--command=", "") | commands],
          excludes,
          kept
        )

      String.starts_with?(arg, "--exclude=") ->
        extract_repeated_options(
          rest,
          commands,
          [String.replace_prefix(arg, "--exclude=", "") | excludes],
          kept
        )

      true ->
        extract_repeated_options(rest, commands, excludes, [arg | kept])
    end
  end

  defp execute(%{version: true}), do: IO.puts("mini-agent #{MiniAgent.version()}")

  defp execute(%{opts: %{help: true}}),
    do:
      IO.puts(
        "Uso: mini-agent [ROOT] [opções]\n\nOpções: --list-only --chat --json --verbose --yes --no-summary --command CMD --help --version"
      )

  defp execute(%{opts: opts, root: root}) do
    if opts[:chat] == true and opts[:command] not in [nil, []],
      do: raise(ArgumentError, "--chat não pode ser combinado com --command")

    if opts[:chat] == true and opts[:list_only] == true,
      do: raise(ArgumentError, "--chat não pode ser combinado com --list-only")

    root = Path.expand(root)

    if not File.dir?(root), do: raise(File.Error, reason: :enoent, action: "access", path: root)
    color = color_enabled?(opts[:color] || "auto", :stdio)
    trace = trace_fun(opts[:verbose] || false, color)
    {:ok, permission} = Permission.start_link(assume_yes: opts[:yes] || false, color: color)
    ask = fn action, category -> Permission.ask(permission, action, category) end

    if opts[:chat] do
      chat_loop(root, opts, trace, ask, color)
    else
      run_once(root, opts, trace, ask, color)
    end
  rescue
    error in [
      ArgumentError,
      File.Error,
      MiniAgent.LocalModelError,
      MiniAgent.CommandPermissionDenied
    ] ->
      code = if match?(%MiniAgent.CommandPermissionDenied{}, error), do: 3, else: 2

      IO.puts(
        :stderr,
        paint("Erro: #{Exception.message(error)}", :red, color_enabled?("auto", :stderr))
      )

      code
  end

  defp run_once(root, opts, trace, ask, color) do
    model = LocalModel.from_environment(model_options(opts))

    {documents, summary} =
      if opts[:list_only] do
        action = "listar documentos em #{root}"

        if not ask.(action, "list"),
          do: raise(MiniAgent.CommandPermissionDenied, message: "listagem negada: #{root}")

        {Documents.scan(root,
           include_hidden: opts[:include_hidden] || false,
           exclude_patterns: opts[:exclude] || []
         ), ""}
      else
        result = ToolAgent.run(model, root, tool_options(opts, trace, ask))
        {Enum.map(result.documents, &MiniAgent.DocumentInfo.public_map/1), result.summary}
      end

    if not opts[:list_only] and not opts[:no_summary],
      do: write_summary(summary, opts[:summary_file] || "summary.md", trace, ask)

    commands = run_commands(opts[:command] || [], opts[:command_cwd], trace, ask)

    if opts[:json],
      do:
        IO.puts(
          MiniAgent.JSON.encode!(%{
            "documents" => documents,
            "summary" => summary,
            "commands" => Enum.map(commands, &MiniAgent.CommandResult.public_map/1)
          })
        ),
      else: print_human(documents, summary, commands, opts[:list_only], color)

    0
  end

  defp chat_loop(root, opts, trace, ask, color) do
    unless opts[:json],
      do:
        IO.puts(
          Permission.paint(
            "Chat iniciado. Digite exit, quit ou Ctrl-D para encerrar.",
            :cyan,
            color
          )
        )

    chat_model = LocalModel.from_environment(model_options(opts))
    chat_loop(root, opts, trace, ask, color, chat_model, [])
  end

  defp chat_loop(root, opts, trace, ask, color, model, history) do
    prompt = if opts[:json], do: "", else: Permission.paint("Você> ", :cyan, color)

    case IO.gets(:stdio, prompt) do
      nil ->
        trace.(["chat:exit"])
        0

      input ->
        request = String.trim(input)

        if request == "",
          do: chat_loop(root, opts, trace, ask, color, model, history),
          else: handle_chat_request(request, root, opts, trace, ask, color, model, history)
    end
  end

  defp handle_chat_request(request, _root, _opts, _trace, _ask, _color, _model, _history)
       when request in ["exit", "quit", "/exit", "/quit", ":q"],
       do: 0

  defp handle_chat_request(request, root, opts, trace, ask, color, model, history) do
    previous =
      Enum.take(history, -6)
      |> Enum.map_join("\n\n", fn {user, answer} -> "Usuário: #{user}\nAssistente: #{answer}" end)

    effective =
      if previous == "",
        do: request,
        else:
          "Contexto da conversa anterior:\n#{previous}\n\nNova solicitação do usuário:\n#{request}"

    result = ToolAgent.run(model, root, tool_options(opts, trace, ask) ++ [request: effective])

    unless opts[:no_summary],
      do: write_summary(result.summary, opts[:summary_file] || "summary.md", trace, ask)

    output = %{
      "documents" => Enum.map(result.documents, &MiniAgent.DocumentInfo.public_map/1),
      "summary" => result.summary,
      "commands" => []
    }

    if opts[:json],
      do: IO.puts(MiniAgent.JSON.encode!(output)),
      else: IO.puts("Assistente:\n#{result.summary}")

    chat_loop(root, opts, trace, ask, color, model, history ++ [{request, result.summary}])
  end

  defp model_options(opts),
    do:
      [
        model: opts[:model],
        provider: opts[:provider],
        api_key: opts[:api_key],
        base_url: opts[:url]
      ]
      |> Enum.reject(fn {_key, value} -> is_nil(value) end)

  defp tool_options(opts, trace, ask),
    do: [
      max_chars_per_document: opts[:max_document_chars] || 12_000,
      max_rounds: opts[:max_rounds] || 8,
      include_hidden: opts[:include_hidden] || false,
      exclude_patterns: opts[:exclude] || [],
      trace: trace,
      ask_permission: ask
    ]

  defp run_commands(commands, cwd, trace, ask) do
    Enum.map(commands, fn command ->
      case CommandRunner.run(command, ask, trace, cwd) do
        {:ok, result} -> result
        {:error, error} -> raise error
      end
    end)
  end

  defp write_summary(summary, path, trace, ask) do
    trace.("summary:permission-required action=#{inspect("gravar o resumo em #{path}")}")

    if not ask.("gravar o resumo em #{path}", "summary"),
      do: raise(MiniAgent.CommandPermissionDenied, message: "gravação negada: #{path}")

    File.mkdir_p!(Path.dirname(path))
    File.write!(path, String.trim_trailing(summary) <> "\n")
    trace.("summary:file path=#{path} chars=#{String.length(summary)}")
  end

  defp print_human(documents, summary, commands, list_only, color) do
    title = if list_only, do: "Documentos encontrados", else: "Documentos lidos"
    IO.puts(Permission.paint("#{title}: #{length(documents)}", :cyan, color))

    Enum.each(documents, fn document ->
      IO.puts(
        "- #{document["path"]} [#{document["bytes"]} bytes]#{if document["truncated"], do: " (truncado)", else: ""}"
      )
    end)

    unless commands == [] do
      IO.puts("\nComandos executados:")

      Enum.each(commands, fn result ->
        IO.puts("- #{result.command} (exit #{result.returncode})\n#{String.trim(result.stdout)}")
      end)
    end

    unless list_only, do: IO.puts("\nResumo:\n\n#{summary}")
  end

  defp trace_fun(false, _color), do: fn _message -> :ok end

  defp trace_fun(true, color),
    do: fn message ->
      message = if is_list(message), do: IO.iodata_to_binary(message), else: message

      style =
        Enum.find_value(@styles, fn {prefix, value} ->
          if String.starts_with?(message, prefix), do: value
        end)

      IO.puts(
        :stderr,
        "[agent] " <> if(style, do: Permission.paint(message, style, color), else: message)
      )
    end

  defp color_enabled?("always", _stream), do: true
  defp color_enabled?("never", _stream), do: false

  defp color_enabled?(_, _stream), do: System.get_env("NO_COLOR") == nil and IO.ANSI.enabled?()

  defp paint(text, color, enabled), do: Permission.paint(text, color, enabled)
end
