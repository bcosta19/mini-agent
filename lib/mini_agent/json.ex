defmodule MiniAgent.JSON do
  @moduledoc "Small wrapper around the JSON implementation shipped with OTP 27."

  def encode!(term), do: :json.encode(term) |> IO.iodata_to_binary()
  def decode!(value) when is_binary(value), do: :json.decode(value)
end
