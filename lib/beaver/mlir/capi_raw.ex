defmodule Beaver.MLIR.CAPI.Raw do
  @moduledoc false
  use Kinda.CodeGen, with: Beaver.MLIR.CAPI.CodeGen, root: Beaver.MLIR.CAPI, codec: Beaver.Native, surface: :raw
  use Kinda.Loader, app: :beaver, name: "BeaverNIF", on_error: :log
  @external_resource Beaver.MLIR.CAPI.CodeGen.declaration_manifest_path()
end
