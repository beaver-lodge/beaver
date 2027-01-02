defmodule Beaver.MLIR.CAPI.CodeGen do
  @moduledoc false
  alias Kinda.CodeGen.DeclarationManifest
  @behaviour Kinda.CodeGen

  @impl Kinda.CodeGen
  def kinds, do: Beaver.MLIR.CAPI.Kinds.kinds()

  @impl Kinda.CodeGen
  def extra_nifs, do: Beaver.MLIR.CAPI.Handwritten.functions()

  @doc false
  def declaration_manifest_path, do: Application.app_dir(:beaver) |> Path.join("priv/capi_manifest.json")

  @impl Kinda.CodeGen
  def declaration_manifest, do: declaration_manifest_path() |> DeclarationManifest.load!()
end
