defmodule MiniAgent.Permission do
  @moduledoc "Deny-by-default, per-category permission prompts."

  def start_link(opts \\ []) do
    Agent.start_link(fn ->
      %{
        always: MapSet.new(),
        assume_yes: Keyword.get(opts, :assume_yes, false),
        color: Keyword.get(opts, :color, false)
      }
    end)
  end

  def ask(agent, action, category) do
    Agent.get_and_update(agent, fn state ->
      if state.assume_yes or MapSet.member?(state.always, category) do
        {true, state}
      else
        IO.write(:stderr, paint("\nPERMISSÃO NECESSÁRIA", :bold_magenta, state.color) <> "\n")
        IO.write(:stderr, "O agente deseja executar: #{action}\n")
        IO.write(:stderr, "Aprovar? [s=sim, N=não, a=sempre nesta sessão] ")
        answer = IO.gets(:stdio, "") || ""
        normalized = String.trim(String.downcase(answer))
        approved = normalized in ["s", "sim", "y", "yes", "a", "sempre", "always"]

        state =
          if normalized in ["a", "sempre", "always"],
            do: %{state | always: MapSet.put(state.always, category)},
            else: state

        status = if approved, do: "aprovado", else: "negado"
        status_color = if approved, do: :green, else: :red
        IO.puts(:stderr, "[permissão] " <> paint(status, status_color, state.color))
        {approved, state}
      end
    end)
  end

  def paint(text, color, true), do: IO.ANSI.format([color, text, :reset]) |> IO.iodata_to_binary()
  def paint(text, _color, false), do: text
end
