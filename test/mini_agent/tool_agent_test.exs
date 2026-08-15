defmodule MiniAgent.ToolAgentTest do
  use ExUnit.Case

  alias MiniAgent.{ChatResponse, ToolAgent}

  @root Path.expand("../..", __DIR__)

  defp response(content, calls \\ []) do
    raw = %{"role" => "assistant", "content" => content}
    raw = if calls == [], do: raw, else: Map.put(raw, "tool_calls", calls)
    %ChatResponse{content: content, tool_calls: calls, raw_message: raw}
  end

  defp call(name, arguments) do
    %{
      "id" => "call-#{name}",
      "function" => %{"name" => name, "arguments" => MiniAgent.JSON.encode!(arguments)}
    }
  end

  test "lists and reads documents without mutating the root" do
    state = Agent.start_link(fn -> 0 end) |> elem(1)

    chat = fn messages, _tools ->
      count = Agent.get_and_update(state, &{&1, &1 + 1})

      case count do
        0 ->
          response("", [call("list_documents", %{"directory" => "./examples"})])

        1 ->
          payload = messages |> List.last() |> Map.fetch!("content") |> MiniAgent.JSON.decode!()
          [document | _] = payload["documents"]
          response("", [call("read_document", %{"path" => document["path"]})])

        _ ->
          response("Resumo final em português.")
      end
    end

    result =
      ToolAgent.run(chat, @root, ask_permission: fn _action, _category -> true end, max_rounds: 5)

    assert result.summary == "Resumo final em português."
    assert result.documents != []
    assert Enum.all?(result.documents, &String.starts_with?(&1.path, "examples/"))
  end

  test "reminds a model that answers before listing" do
    state = Agent.start_link(fn -> 0 end) |> elem(1)

    chat = fn _messages, _tools ->
      count = Agent.get_and_update(state, &{&1, &1 + 1})

      case count do
        0 -> response("sem ferramentas")
        1 -> response("", [call("list_documents", %{})])
        2 -> response("", [call("read_document", %{"path" => "examples/readme.md"})])
        _ -> response("Resumo final em português.")
      end
    end

    result = ToolAgent.run(chat, @root, max_rounds: 6)
    assert result.summary == "Resumo final em português."
    assert length(result.documents) == 1
  end

  test "denied reads finish without documents" do
    chat = fn messages, _tools ->
      cond do
        length(messages) == 2 ->
          response("", [call("list_documents", %{"directory" => "./examples"})])

        length(messages) == 4 ->
          response("", [call("read_document", %{"path" => "examples/readme.md"})])

        true ->
          response("Resumo final em português.")
      end
    end

    result =
      ToolAgent.run(chat, @root,
        ask_permission: fn _action, category -> category != "read" end,
        max_rounds: 5
      )

    assert result.documents == []
  end
end
