exclude = [
  stderr: true,
  unix: not match?({:unix, _}, :os.type()),
  moon: System.find_executable("moon") == nil and not File.exists?(Path.expand("~/.moon/bin/moon")),
  cuda: :os.type() != {:unix, :linux},
  cuda_runtime: :os.type() != {:unix, :linux} or System.get_env("CI") == "true"
]

exclude = if System.get_env("BEAVER_TRITON_PREBUILT_DIR") == nil, do: exclude ++ [:triton], else: exclude
ExUnit.configure(exclude: exclude)
IO.puts("OS PID: #{System.pid()}")
ExUnit.start()
