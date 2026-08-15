defmodule MiniAgent.Documents do
  @moduledoc "Safe recursive document discovery."

  alias MiniAgent.DocumentInfo

  @supported_extensions ~w(.txt .md .markdown .rst .json .csv)
  @excluded_dirs ~w(.git .venv venv __pycache__ node_modules)

  def supported_extensions, do: @supported_extensions

  def scan(root, opts \\ []) do
    include_hidden = Keyword.get(opts, :include_hidden, false)
    patterns = opts |> Keyword.get(:exclude_patterns, []) |> List.wrap()
    root = Path.expand(root)

    root
    |> Path.join("**/*")
    |> Path.wildcard(match_dot: include_hidden)
    |> Enum.filter(&File.regular?/1)
    |> Enum.map(fn path -> {path, Path.relative_to(path, root)} end)
    |> Enum.reject(fn {_path, relative} -> excluded?(relative, include_hidden) end)
    |> Enum.reject(fn {_path, relative} -> glob_match?(relative, patterns) end)
    |> Enum.filter(fn {path, _relative} -> extension(path) in @supported_extensions end)
    |> Enum.sort_by(fn {_path, relative} -> relative end)
    |> Enum.map(fn {path, relative} ->
      %{"path" => relative, "extension" => extension(path), "bytes" => file_size(path)}
    end)
  end

  def document_for(path, text, bytes, max_chars) do
    %DocumentInfo{
      path: path,
      extension: extension(path),
      bytes: bytes,
      characters: String.length(text),
      content: String.slice(text, 0, max_chars),
      truncated: String.length(text) > max_chars
    }
  end

  defp extension(path), do: path |> Path.extname() |> String.downcase()
  defp file_size(path), do: File.stat!(path).size

  defp excluded?(relative, include_hidden) do
    relative
    |> Path.split()
    |> Enum.any?(fn part ->
      part in @excluded_dirs or
        String.ends_with?(part, ".egg-info") or
        (not include_hidden and String.starts_with?(part, "."))
    end)
  end

  defp glob_match?(_relative, []), do: false

  defp glob_match?(relative, patterns) do
    Enum.any?(patterns, fn pattern ->
      regex =
        "^" <>
          (pattern |> Regex.escape() |> String.replace("\\*", ".*") |> String.replace("\\?", ".")) <>
          "$"

      Regex.match?(Regex.compile!(regex), relative)
    end)
  end
end

defmodule MiniAgent.ToolAgentResult do
  defstruct documents: [], summary: ""
end

defmodule MiniAgent.ToolAgent do
  @moduledoc "Tool-calling loop that mediates listing and reading documents."

  alias MiniAgent.{Documents, JSON, LocalModel, LocalModelError, ToolAgentResult}

  def tools do
    [
      %{
        "type" => "function",
        "function" => %{
          "name" => "list_documents",
          "description" =>
            "List supported documents. Optionally provide a directory path relative to the workspace; call this first.",
          "parameters" => %{
            "type" => "object",
            "properties" => %{
              "directory" => %{
                "type" => "string",
                "description" => "Optional directory path to scan, such as ./examples"
              }
            }
          }
        }
      },
      %{
        "type" => "function",
        "function" => %{
          "name" => "read_document",
          "description" => "Read one or more documents returned by list_documents.",
          "parameters" => %{
            "type" => "object",
            "properties" => %{
              "path" => %{"type" => "string", "description" => "Relative path of one document"},
              "paths" => %{
                "type" => "array",
                "items" => %{"type" => "string"},
                "description" => "Relative paths when reading more than one document"
              }
            }
          }
        }
      }
    ]
  end

  def run(model, root, opts \\ []) do
    root = Path.expand(root)
    if not File.dir?(root), do: raise(File.Error, reason: :enoent, action: "access", path: root)

    state = %{
      model: model,
      root: root,
      ask_permission: Keyword.get(opts, :ask_permission, fn _action, _category -> true end),
      trace: Keyword.get(opts, :trace, fn _message -> :ok end),
      max_chars: Keyword.get(opts, :max_chars_per_document, 12_000),
      max_rounds: Keyword.get(opts, :max_rounds, 8),
      include_hidden: Keyword.get(opts, :include_hidden, false),
      exclude_patterns: Keyword.get(opts, :exclude_patterns, []),
      documents: %{},
      list_called: false
    }

    if state.max_chars <= 0 or state.max_rounds <= 0,
      do: raise(ArgumentError, "tool-agent limits must be positive")

    request =
      Keyword.get(opts, :request) ||
        "Study directory: #{root}\nList its documents and summarize their contents."

    messages = [
      %{
        "role" => "system",
        "content" =>
          "You are a study agent using tools. You MUST call list_documents first, then call read_document for the useful files. The list_documents tool accepts an optional directory path relative to the workspace. Do not invent file names or document contents. After reading enough, answer in Portuguese with a concise summary, main points, and concepts to review."
      },
      %{"role" => "user", "content" => request}
    ]

    loop(state, messages, 1)
  end

  defp loop(state, _messages, round) when round > state.max_rounds do
    raise LocalModelError, message: "tool loop exceeded #{state.max_rounds} rounds"
  end

  defp loop(state, messages, round) do
    trace(state, "llm:request round=#{round} messages=#{length(messages)} tools=2")
    response = chat(state.model, messages)

    if response.content != "" do
      trace(state, "llm:answer:start")
      response.content |> String.split("\n") |> Enum.each(&trace(state, "llm:answer #{&1}"))
      trace(state, "llm:answer:end")
    end

    if response.tool_calls == [] do
      cond do
        response.content == "" ->
          raise LocalModelError,
            message: "model returned neither a final answer nor a tool request"

        not state.list_called ->
          trace(state, "agent:reminder model must call list_documents first")

          loop(
            state,
            messages ++
              [
                %{
                  "role" => "user",
                  "content" => "Call list_documents before giving a final answer."
                }
              ],
            round + 1
          )

        true ->
          trace(state, "llm:final chars=#{String.length(response.content)}")
          %ToolAgentResult{documents: Map.values(state.documents), summary: response.content}
      end
    else
      messages = messages ++ [response.raw_message]
      {state, messages} = Enum.reduce(response.tool_calls, {state, messages}, &run_call/2)
      loop(state, messages, round + 1)
    end
  end

  defp chat(model, messages) when is_function(model, 2), do: model.(messages, tools())

  defp chat(%{model: model}, messages), do: LocalModel.chat(model, messages, tools())

  defp run_call(call, {state, messages}) do
    name = get_key(call, "function") |> get_key("name")
    name = if is_binary(name), do: name, else: "unknown"
    arguments = arguments(call)
    trace(state, "llm:tool-request name=#{name} arguments=#{inspect(arguments)}")
    state = if name == "list_documents", do: %{state | list_called: true}, else: state
    {state, result} = execute_tool(state, name, arguments)
    {state, result} = extract_documents(result, state)
    message = %{"role" => "tool", "content" => JSON.encode!(result)}

    message =
      if get_key(state.model, :provider) == "openai" and is_binary(get_key(call, "id")),
        do: Map.put(message, "tool_call_id", get_key(call, "id")),
        else: Map.put(message, "tool_name", name)

    trace(state, "llm:tool-result name=#{name} chars=#{String.length(JSON.encode!(result))}")
    {state, messages ++ [message]}
  end

  defp execute_tool(state, "list_documents", arguments),
    do: {state, list_documents(state, arguments)}

  defp execute_tool(state, "read_document", arguments),
    do: {state, read_document(state, arguments)}

  defp execute_tool(state, name, _arguments),
    do: {state, %{"ok" => false, "error" => "unknown tool: #{name}"}}

  defp list_documents(state, arguments) do
    requested = get_key(arguments, "directory")

    with {:ok, target} <- target_directory(state.root, requested),
         :ok <- approve(state, "listar documentos em #{target}", "list"),
         true <- File.dir?(target) do
      prefix = if target == state.root, do: "", else: Path.relative_to(target, state.root) <> "/"

      entries =
        Documents.scan(target,
          include_hidden: state.include_hidden,
          exclude_patterns: state.exclude_patterns
        )

      entries = Enum.map(entries, &Map.update!(&1, "path", fn path -> prefix <> path end))
      trace(state, "tool:result name=list_documents count=#{length(entries)}")
      %{"ok" => true, "documents" => entries}
    else
      {:error, error} -> %{"ok" => false, "error" => error}
      false -> %{"ok" => false, "error" => "not a directory: #{requested || state.root}"}
    end
  end

  defp read_document(state, arguments) do
    paths = get_key(arguments, "paths")

    cond do
      is_binary(paths) ->
        case decode_paths(paths) do
          paths when is_list(paths) -> read_many(state, paths)
          _ -> read_one(state, arguments)
        end

      is_list(paths) ->
        read_many(state, paths)

      true ->
        read_one(state, arguments)
    end
  end

  defp read_many(state, paths) do
    results =
      Enum.map(paths, fn
        path when is_binary(path) -> read_one(state, %{"path" => path})
        _ -> %{"ok" => false, "error" => "path must be a string"}
      end)

    %{"ok" => results != [] and Enum.all?(results, &(&1["ok"] == true)), "documents" => results}
  end

  defp read_one(state, arguments) do
    relative = get_key(arguments, "path") || get_key(arguments, "document_path")

    with true <- is_binary(relative) and String.trim(relative) != "",
         {:ok, path, normalized} <- safe_path(state.root, relative),
         true <- (Path.extname(path) |> String.downcase()) in Documents.supported_extensions(),
         :ok <- approve(state, "ler o documento #{normalized}", "read"),
         {:ok, raw} <- File.read(path),
         true <- String.valid?(raw) do
      document = Documents.document_for(normalized, raw, byte_size(raw), state.max_chars)

      trace(
        state,
        "tool:result name=read_document path=#{normalized} chars=#{String.length(raw)}"
      )

      # The process state is updated by the caller through this private return convention.
      put_document_result(state, document)
    else
      false -> %{"ok" => false, "error" => "path must be a non-empty string"}
      {:error, error} -> %{"ok" => false, "error" => error}
      _ -> %{"ok" => false, "error" => "could not read document"}
    end
  end

  defp put_document_result(_state, document) do
    # Tool results need to carry the new document back to the loop state.
    %{
      "ok" => true,
      "path" => document.path,
      "content" => document.content,
      "truncated" => document.truncated,
      "__document__" => document
    }
  end

  defp target_directory(root, nil), do: {:ok, Path.expand(root)}

  defp target_directory(root, directory) when is_binary(directory) do
    if String.trim(directory) == "",
      do: {:error, "directory must be a non-empty string"},
      else:
        contained_path(
          root,
          expand_user(directory, root),
          "directory must stay inside the workspace"
        )
  end

  defp target_directory(_root, _), do: {:error, "directory must be a non-empty string"}

  defp safe_path(root, relative) do
    candidate = Path.expand(relative, root)

    case contained_path(root, candidate, "path must stay inside the study directory") do
      {:ok, path} -> {:ok, path, Path.relative_to(path, root)}
      error -> error
    end
  end

  defp contained_path(root, candidate, message) do
    root = Path.expand(root)
    relative = Path.relative_to(Path.expand(candidate), root)

    if relative == "" or (relative != ".." and not String.starts_with?(relative, "../")),
      do: {:ok, Path.expand(candidate)},
      else: {:error, message}
  end

  defp expand_user("~" <> rest, root), do: Path.expand(System.user_home!() <> rest, root)
  defp expand_user(path, _root), do: path

  defp approve(state, action, category) do
    trace(state, "tool:permission-required name=#{category} action=#{inspect(action)}")

    if state.ask_permission.(action, category),
      do: :ok,
      else: {:error, "permission denied for #{category}"}
  end

  defp arguments(call) do
    raw = call |> get_key("function") |> get_key("arguments")

    cond do
      is_map(raw) ->
        raw

      is_binary(raw) ->
        try do
          JSON.decode!(raw)
        rescue
          _ -> %{}
        end

      true ->
        %{}
    end
  end

  defp decode_paths(value) do
    try do
      JSON.decode!(value)
    rescue
      _ -> nil
    end
  end

  defp get_key(map, key) when is_map(map) and is_binary(key),
    do: Map.get(map, key) || Map.get(map, String.to_atom(key))

  defp get_key(map, key) when is_map(map), do: Map.get(map, key)
  defp get_key(_, _), do: nil

  defp extract_documents(%{} = result, state) do
    case Map.pop(result, "__document__") do
      {document, result} when not is_nil(document) ->
        state = %{state | documents: Map.put(state.documents, document.path, document)}
        {state, result}

      {nil, result} ->
        Enum.reduce(result, {state, %{}}, fn {key, value}, {state, clean} ->
          {state, value} = extract_documents(value, state)
          {state, Map.put(clean, key, value)}
        end)
    end
  end

  defp extract_documents(list, state) when is_list(list) do
    {list, state} =
      Enum.map_reduce(list, state, fn value, state ->
        {state, value} = extract_documents(value, state)
        {value, state}
      end)

    {state, list}
  end

  defp extract_documents(value, state), do: {state, value}
  defp trace(state, message) when is_list(message), do: trace(state, IO.iodata_to_binary(message))
  defp trace(state, message), do: state.trace.(message)
end
