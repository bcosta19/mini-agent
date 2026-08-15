defmodule MiniAgent.MixProject do
  use Mix.Project

  def project do
    [
      app: :mini_agent,
      version: "0.1.0",
      elixir: "~> 1.18",
      start_permanent: Mix.env() == :prod,
      escript: [main_module: MiniAgent.CLI, name: "mini-agent"],
      deps: []
    ]
  end

  def application do
    [extra_applications: [:inets, :ssl]]
  end
end
