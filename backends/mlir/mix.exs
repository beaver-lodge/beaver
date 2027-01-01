defmodule BeaverMLIR.MixProject do
  use Mix.Project

  def project do
    [
      app: :beaver_mlir,
      version: "2.0.0-dev",
      elixir: "~> 1.18",
      start_permanent: Mix.env() == :prod,
      deps: deps(),
      description:
        "Optional Beaver 2.0 L2b MLIR / Triton / CUDA / Transform schedule backend with coarse-grained worker isolation."
    ]
  end

  def application do
    [
      extra_applications: [:logger]
    ]
  end

  # RFC 0001 Phase 3: standalone optional L2b package with zero legacy core deps.
  defp deps do
    []
  end
end
