defmodule MiniAgent.DocumentInfo do
  @moduledoc "Metadata and bounded text content for an approved document read."

  defstruct [:path, :extension, :bytes, :characters, :content, truncated: false]

  def public_map(%__MODULE__{} = document) do
    %{
      "path" => document.path,
      "extension" => document.extension,
      "bytes" => document.bytes,
      "characters" => document.characters,
      "truncated" => document.truncated
    }
  end
end
