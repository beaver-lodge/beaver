defmodule Beaver.MixProject do
  use Mix.Project

  def project do
    [
      app: :beaver,
      version: "2.0.0-dev",
      elixir: "~> 1.18",
      start_permanent: Mix.env() == :prod,
      elixirc_paths: ["lib"],
      deps: deps(),
      description: description(),
      docs: docs(),
      package: package(),
      dialyzer: [
        ignore_warnings: ".dialyzer_ignore.exs",
        plt_core_path: ".dialyzer/core.plt",
        plt_local_path: ".dialyzer/project.plt"
      ]
    ]
  end

  defp description do
    "Beaver 2.0: layered zero-MLIR-by-default compiler toolkit (MoonBit L1 core, dlopen llvm-lite L2a, OTP autotuner L3)"
  end

  defp docs do
    [
      main: "Beaver",
      extras: [
        "guides/architecture.md",
        "guides/beaver-2-0-migration.md",
        "rfc/0001-beaver-2-0-layered-architecture-and-refactor.md",
        "CONTRIBUTING.md",
        "README.md"
      ],
      api_reference: false,
      groups_for_modules: [
        "Core (L1 Client & DSL)": [
          Beaver,
          ~r"^Beaver\.Core"
        ],
        "LLVM-Lite Backend (L2a)": [
          Beaver.LLVM.Lite
        ],
        "Build, Workers & Autotuning (L3)": [
          Beaver.Autotuner,
          Beaver.Parallel,
          ~r"^Beaver\.Build"
        ],
        "SSA & WASM Utilities": [
          ~r"^Beaver\.SSA",
          ~r"^Beaver\.Wasm"
        ],
        Migration: [
          Beaver.Deprecation
        ]
      ]
    ]
  end

  @external_files __DIR__ |> Path.join("external_files.txt") |> File.read!()
  defp package do
    [
      licenses: ["Apache-2.0", "MIT"],
      links: %{"GitHub" => "https://github.com/beaver-lodge/beaver"},
      files: ~w{
        lib .formatter.exs mix.exs README* LICENSE
        external_files.txt
        #{@external_files}
      }
    ]
  end

  def application do
    [
      mod: {Beaver.Application, []},
      extra_applications: [:logger]
    ]
  end

  # RFC 0001 Phase 3b: zero Kinda, zero elixir_make, zero CMake, zero compile-time LLVM/MLIR deps.
  defp deps do
    [
      {:telemetry, "~> 1.0"},
      {:ex_doc, ">= 0.0.0", only: :dev, runtime: false},
      {:credo, "~> 1.7", only: [:dev, :test], runtime: false},
      {:dialyxir, "~> 1.4", only: :dev, runtime: false}
    ]
  end
end
