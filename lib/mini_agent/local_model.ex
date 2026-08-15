defmodule MiniAgent.LocalModelError do
  defexception message: "model request failed"
end

defmodule MiniAgent.ChatResponse do
  defstruct content: "", tool_calls: [], raw_message: %{}
end

defmodule MiniAgent.LocalModel do
  @moduledoc "HTTP client for local Ollama and OpenAI-compatible chat APIs."

  alias MiniAgent.{ChatResponse, JSON, LocalModelError}

  defstruct model: "llama3.2:latest",
            base_url: "http://127.0.0.1:11434",
            timeout: 120.0,
            api_key: nil,
            provider: "ollama"

  def from_environment(opts \\ []) do
    explicit_key = Keyword.get(opts, :api_key)

    selected_key =
      explicit_key || env("MODEL_API_KEY") || env("OPENAI_API_KEY") || env("LOCAL_MODEL_API_KEY")

    requested_provider = Keyword.get(opts, :provider)

    provider =
      cond do
        requested_provider not in [nil, "auto"] -> requested_provider
        env("MODEL_PROVIDER") -> env("MODEL_PROVIDER")
        selected_key -> "openai"
        true -> "ollama"
      end

    base_url =
      Keyword.get(opts, :base_url) ||
        if(provider == "openai",
          do: env("MODEL_API_URL") || env("OPENAI_BASE_URL") || "https://api.openai.com/v1",
          else: env("LOCAL_MODEL_URL") || "http://127.0.0.1:11434"
        )

    timeout_text = env("MODEL_TIMEOUT") || env("LOCAL_MODEL_TIMEOUT") || "120"

    timeout =
      case Float.parse(timeout_text) do
        {value, ""} when value > 0 -> value
        _ -> raise ArgumentError, "valor inválido para MODEL_TIMEOUT: #{inspect(timeout_text)}"
      end

    model = Keyword.get(opts, :model) || env("MODEL") || env("LOCAL_MODEL") || "llama3.2:latest"

    if String.trim(model) == "", do: raise(ArgumentError, "model cannot be empty")

    if provider not in ["ollama", "openai"],
      do: raise(ArgumentError, "provider must be 'ollama' or 'openai'")

    %__MODULE__{
      model: model,
      base_url: String.trim_trailing(base_url, "/"),
      timeout: timeout,
      api_key: selected_key,
      provider: provider
    }
  end

  def generate(%__MODULE__{provider: "openai"} = client, prompt) do
    client
    |> chat([%{"role" => "user", "content" => prompt}], [])
    |> content!()
  end

  def generate(%__MODULE__{} = client, prompt) do
    body =
      post(client, "/api/generate", %{
        "model" => client.model,
        "prompt" => prompt,
        "stream" => false
      })

    case Map.get(body, "response") do
      answer when is_binary(answer) and byte_size(answer) > 0 -> String.trim(answer)
      _ -> raise LocalModelError, message: "model response did not contain text in 'response'"
    end
  end

  def chat(client, messages, tools \\ [])

  def chat(%__MODULE__{provider: "openai"} = client, messages, tools) do
    payload = %{"model" => client.model, "messages" => messages, "stream" => false}
    payload = if tools == [], do: payload, else: Map.put(payload, "tools", tools)
    body = post(client, "/chat/completions", payload)

    with [choice | _] <- Map.get(body, "choices", []),
         message when is_map(message) <- Map.get(choice, "message") do
      normalize_message(message)
    else
      _ -> raise LocalModelError, message: "API response did not contain a chat message"
    end
  end

  def chat(%__MODULE__{} = client, messages, tools) do
    payload = %{"model" => client.model, "messages" => messages, "stream" => false}
    payload = if tools == [], do: payload, else: Map.put(payload, "tools", tools)
    body = post(client, "/api/chat", payload)

    case Map.get(body, "message") do
      message when is_map(message) -> normalize_message(message)
      _ -> raise LocalModelError, message: "model response did not contain a chat message"
    end
  end

  defp normalize_message(message) do
    content = Map.get(message, "content") || ""
    tool_calls = Map.get(message, "tool_calls", [])

    if is_binary(content) and is_list(tool_calls) do
      %ChatResponse{
        content: String.trim(content),
        tool_calls: Enum.filter(tool_calls, &is_map/1),
        raw_message: message
      }
    else
      raise LocalModelError, message: "model returned an invalid chat message"
    end
  end

  defp content!(%ChatResponse{content: content}) when byte_size(content) > 0, do: content
  defp content!(_), do: raise(LocalModelError, message: "model response did not contain text")

  defp post(%__MODULE__{} = client, endpoint, payload) do
    :inets.start()
    :ssl.start()
    url = String.to_charlist(client.base_url <> endpoint)
    headers = [{~c"content-type", ~c"application/json"} | authorization_header(client)]
    request = {:post, {url, headers, ~c"application/json", JSON.encode!(payload)}}

    options = [
      {:timeout, trunc(client.timeout * 1_000)},
      {:connect_timeout, trunc(client.timeout * 1_000)}
    ]

    response = :httpc.request(:post, request, options, [])

    case response do
      {:ok, {{_version, status, _reason}, _headers, body}} when status >= 200 and status < 300 ->
        decode_body(body)

      {:ok, {{_version, status, reason}, _headers, body}} ->
        detail = body |> to_string() |> String.trim()
        raise LocalModelError, message: "model returned HTTP #{status}: #{detail || reason}"

      {:error, reason} ->
        raise LocalModelError,
          message: "could not reach model at #{client.base_url}: #{inspect(reason)}"
    end
  end

  defp decode_body(body) do
    decoded =
      try do
        body |> to_string() |> JSON.decode!()
      rescue
        _ -> raise LocalModelError, message: "model returned invalid JSON"
      end

    if is_map(decoded),
      do: decoded,
      else: raise(LocalModelError, message: "model returned a non-object JSON response")
  end

  defp authorization_header(%__MODULE__{api_key: key}) when is_binary(key) and key != "" do
    [{~c"authorization", String.to_charlist("Bearer " <> key)}]
  end

  defp authorization_header(_), do: []
  defp env(name), do: System.get_env(name)
end
