unix? = match?({:unix, _}, :os.type())

moon_available? =
  System.find_executable("moon") != nil or File.exists?(Path.expand("~/.moon/bin/moon"))

llvm_runtime_available? =
  unix? and
    (Enum.any?(~w(BEAVER_LLVM_LIB LLVM_PREFIX LLVM_SYSPATH), fn env ->
       val = System.get_env(env)
       is_binary(val) and val != ""
     end) or
       Enum.any?(
         [
           "/usr/lib/x86_64-linux-gnu/libLLVM-24.so",
           "/usr/lib/x86_64-linux-gnu/libLLVM-23.so",
           "/usr/lib/x86_64-linux-gnu/libLLVM-22.so",
           "/usr/lib/x86_64-linux-gnu/libLLVM-21.so",
           "/usr/lib/x86_64-linux-gnu/libLLVM-20.so",
           "/usr/lib/x86_64-linux-gnu/libLLVM-19.so",
           "/usr/lib/x86_64-linux-gnu/libLLVM-18.so",
           "/usr/lib/aarch64-linux-gnu/libLLVM-24.so",
           "/usr/lib/aarch64-linux-gnu/libLLVM-21.so",
           "/usr/lib/aarch64-linux-gnu/libLLVM-20.so",
           "/usr/lib/aarch64-linux-gnu/libLLVM-19.so",
           "/usr/lib/aarch64-linux-gnu/libLLVM-18.so",
           "/usr/lib/llvm-24/lib/libLLVM.so",
           "/usr/lib/llvm-21/lib/libLLVM.so",
           "/usr/lib/llvm-20/lib/libLLVM.so",
           "/usr/lib/llvm-19/lib/libLLVM.so",
           "/usr/lib/llvm-18/lib/libLLVM.so",
           "/opt/homebrew/opt/llvm/lib/libLLVM.dylib",
           "/opt/homebrew/opt/llvm@21/lib/libLLVM.dylib",
           "/opt/homebrew/opt/llvm@20/lib/libLLVM.dylib",
           "/opt/homebrew/opt/llvm@19/lib/libLLVM.dylib",
           "/opt/homebrew/opt/llvm@18/lib/libLLVM.dylib",
           "/usr/local/opt/llvm/lib/libLLVM.dylib",
           Path.expand("~/garage/llvm-prebuilt/lib/libLLVM.so")
         ],
         &File.exists?/1
       ))

ExUnit.configure(
  exclude: [
    unix: not unix?,
    moon: not moon_available?,
    llvm_lite: not llvm_runtime_available?
  ]
)

IO.puts("OS PID: #{System.pid()}")
ExUnit.start()
