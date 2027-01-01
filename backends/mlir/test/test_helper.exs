exclude =
  case :os.type() do
    {:win32, _} -> [:unix]
    _ -> []
  end

ExUnit.start(exclude: exclude)
