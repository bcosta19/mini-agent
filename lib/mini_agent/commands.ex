defmodule MiniAgent.CommandPermissionDenied do
  defexception message: "command permission denied"
end

defmodule MiniAgent.CommandResult do
  defstruct [:command, :returncode, :stdout, :stderr, approved: true]

  def public_map(%__MODULE__{} = result) do
    %{
      "command" => result.command,
      "returncode" => result.returncode,
      "stdout" => result.stdout,
      "stderr" => result.stderr,
      "approved" => result.approved
    }
  end
end

defmodule MiniAgent.CommandRunner do
  @moduledoc "Runs approved commands without invoking a shell."

  alias MiniAgent.{CommandPermissionDenied, CommandResult}

  def run(command, ask_permission, trace, cwd \\ nil) do
    with {:ok, argv} <- split_command(command) do
      trace.(["command:permission-required command=", inspect(command)])

      if ask_permission.(command, "command") do
        trace.(["command:start cwd=", cwd || "."])
        [program | args] = argv

        command_options =
          [stderr_to_stdout: false] ++ if(cwd, do: [cd: cwd], else: [])

        {output, returncode} = System.cmd(program, args, command_options)

        result = %CommandResult{
          command: command,
          returncode: returncode,
          stdout: output,
          stderr: ""
        }

        trace.([
          "command:done returncode=",
          Integer.to_string(returncode),
          " stdout_chars=",
          Integer.to_string(String.length(output)),
          " stderr_chars=0"
        ])

        {:ok, result}
      else
        trace.("command:denied")
        {:error, %CommandPermissionDenied{message: "command denied: #{command}"}}
      end
    end
  rescue
    error in [ArgumentError, ErlangError] -> {:error, error}
  end

  def split_command(command) when is_binary(command) do
    chars = String.to_charlist(command)
    parse_chars(chars, [], [], nil, false)
  end

  def split_command(_), do: {:error, ArgumentError.exception("command must be a string")}

  defp parse_chars([], argv, current, nil, _escaped) do
    argv = finish_word(argv, current)

    if argv == [] do
      {:error, ArgumentError.exception("command cannot be empty")}
    else
      {:ok, Enum.reverse(argv)}
    end
  end

  defp parse_chars([], _argv, _current, quote, _escaped),
    do: {:error, ArgumentError.exception("invalid command quoting: unterminated #{quote} quote")}

  defp parse_chars([?\\ | rest], argv, current, quote, _escaped) when quote != ?' do
    case rest do
      [] -> parse_chars([], argv, [?\\ | current], quote, true)
      [char | tail] -> parse_chars(tail, argv, [char | current], quote, true)
    end
  end

  defp parse_chars([quote | rest], argv, current, nil, _escaped) when quote in [?', ?"] do
    parse_chars(rest, argv, current, quote, false)
  end

  defp parse_chars([quote | rest], argv, current, quote, _escaped),
    do: parse_chars(rest, argv, current, nil, false)

  defp parse_chars([char | rest], argv, current, nil, _escaped) when char in [32, 9, 10, 13] do
    parse_chars(rest, finish_word(argv, current), [], nil, false)
  end

  defp parse_chars([char | rest], argv, current, quote, _escaped),
    do: parse_chars(rest, argv, [char | current], quote, false)

  defp finish_word(argv, []), do: argv
  defp finish_word(argv, current), do: [current |> Enum.reverse() |> List.to_string() | argv]
end
