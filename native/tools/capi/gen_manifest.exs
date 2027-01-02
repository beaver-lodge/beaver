{opts, _, _} =
  OptionParser.parse(System.argv(),
    strict: [declaration: :string, callback_bridge: :string, ast: :string, kinda_lib: :string]
  )

kinda_lib = Keyword.fetch!(opts, :kinda_lib)
Code.require_file(Path.join(kinda_lib, "wrapper/standalone.ex"))
Kinda.Wrapper.Standalone.load!(kinda_lib)

defmodule Beaver.CAPI.ManifestGenerator do
  @moduledoc false
  @behaviour Kinda.Wrapper.Policy

  alias Kinda.Wrapper.{CallbackBridge, Function}

  @policy_markers [
    {"BeaverCapiPolicyDiagnostics__", "diagnostics"},
    {"BeaverCapiPolicyDirtyCPUAndIO__", "dirty_cpu_io"},
    {"BeaverCapiPolicyCallbackBridge__", "callback_bridge"},
    {"BeaverCapiPolicyCallbackRuntime__", "callback_runtime"},
    {"BeaverCapiPolicyManualAdapter__", "manual_adapter"},
    {"BeaverCapiPolicyManualRuntime__", "manual_runtime"},
    {"BeaverCapiPolicyExclude__", "exclude"}
  ]

  @bridge_defaults %{
    runtime: :native_collector,
    scheduler: :normal,
    owner: :caller,
    lifetime: :nif_call,
    destructor: :stack
  }

  @manual_bridges Map.new(
                    [
                      {"mlirInferTypeOpInterfaceInferReturnTypes", "infer_return_types", %{}},
                      {"mlirInferShapedTypeOpInterfaceInferReturnTypes", "infer_return_type_components", %{}},
                      {"beaverTranslateModuleToLLVMIRText", "translate_module_to_llvm_ir",
                       %{scheduler: :dirty_cpu, destructor: :native_owner}},
                      {"beaverCompileLLVMIRToPTX", "compile_llvm_ir_to_ptx",
                       %{scheduler: :dirty_cpu, destructor: :native_owner}},
                      {"beaverContextEnableOptimizationRemarks", "optimization_remarks_attach",
                       %{
                         runtime: :native_notification,
                         scheduler: :mlir_worker,
                         owner: :context,
                         lifetime: :remark_engine,
                         destructor: :native_owner
                       }},
                      {"mlirTransformStateForEachPayloadOp", "transform_state_payload_ops", %{}},
                      {"mlirTransformStateForEachPayloadValue", "transform_state_payload_values", %{}},
                      {"mlirTransformStateForEachParam", "transform_state_params", %{}},
                      {"mlirMemoryEffectsOpInterfaceGetEffects", "memory_effects_query_async",
                       %{scheduler: :context_worker, lifetime: :async_operation}},
                      {"mlirValueReplaceUsesWithIf", "value_replace_uses_with_if",
                       %{
                         runtime: :manual_async_callback,
                         scheduler: :context_worker,
                         owner: :beam_process,
                         lifetime: :async_operation,
                         destructor: :native_owner
                       }}
                    ],
                    fn {source, wrapper, overrides} ->
                      {String.to_atom(source),
                       @bridge_defaults |> Map.merge(overrides) |> Map.put(:wrapper_name, "beaver_raw_" <> wrapper)}
                    end
                  )

  @runtime_declarations Map.new(
                          [
                            {"mlirDynamicOpTraitCreate", "dynamic_trait_attach",
                             ~w(context operation_name type_id verify_callback verify_regions_callback timeout_ms)a},
                            {"mlirDynamicOpDefinitionSetGetCanonicalizationPatternsFn",
                             "dynamic_op_set_canonicalization_patterns",
                             ~w(context operation_name callback timeout_ms)a},
                            {"mlirTypeConverterAddConversion", "type_converter_add_conversion",
                             ~w(registration callback timeout_ms)a},
                            {"mlirTypeConverterAdd1ToNConversion", "type_converter_add_1_to_n_conversion",
                             ~w(registration callback timeout_ms)a},
                            {"mlirTypeConverterAddSourceMaterialization", "type_converter_add_source_materialization",
                             ~w(registration callback timeout_ms)a},
                            {"mlirTypeConverterAddTargetMaterialization", "type_converter_add_target_materialization",
                             ~w(registration callback timeout_ms)a},
                            {"mlirTypeConverterAdd1ToNTargetMaterialization",
                             "type_converter_add_1_to_n_target_materialization", ~w(registration callback timeout_ms)a},
                            {"mlirConversionTargetAddDynamicallyLegalOp", "conversion_target_add_dynamic_op",
                             ~w(registration operation_name callback timeout_ms)a},
                            {"mlirConversionTargetAddDynamicallyLegalDialect", "conversion_target_add_dynamic_dialect",
                             ~w(registration dialect_name callback timeout_ms)a},
                            {"mlirConversionTargetMarkOpRecursivelyLegal", "conversion_target_mark_recursively_legal",
                             ~w(registration operation_name callback timeout_ms)a},
                            {"mlirConversionTargetMarkUnknownOpDynamicallyLegal",
                             "conversion_target_mark_unknown_dynamic", ~w(registration callback timeout_ms)a},
                            {"mlirOpConversionPatternCreate", "conversion_pattern_add",
                             ~w(pattern_set root_name benefit context type_converter_registration callback one_to_n timeout_ms)a},
                            {"mlirConditionallySpeculatableOpInterfaceAttachFallbackModel",
                             "conditionally_speculatable_attach_fallback_model",
                             ~w(context operation_name callback timeout_ms)a},
                            {"mlirMemoryEffectsOpInterfaceAttachFallbackModel", "memory_effects_attach_fallback_model",
                             ~w(context operation_name callback timeout_ms)a},
                            {"mlirTransformOpInterfaceAttachFallbackModel",
                             "transform_op_interface_attach_fallback_model",
                             ~w(context operation_name apply_callback allows_repeated_handle_operands_callback timeout_ms)a},
                            {"mlirPatternDescriptorOpInterfaceAttachFallbackModel",
                             "pattern_descriptor_op_interface_attach_fallback_model",
                             ~w(context operation_name populate_patterns_callback populate_patterns_with_state_callback timeout_ms)a}
                          ],
                          fn {source, name, params} ->
                            {String.to_atom(source), %{name: String.to_atom("beaver_raw_" <> name), params: params}}
                          end
                        )

  @default_facets ~w(beam_callback lifetime_contract scheduler_contract rich_input_decoder)a
  @collector_facets ~w(native_collector context_owned_handles)a

  def run(opts) do
    ast =
      case Keyword.get(opts, :ast) do
        nil -> IO.binread(:stdio, :eof)
        path -> File.read!(path)
      end
      |> JSON.decode!()

    :persistent_term.put({__MODULE__, :policy}, policy_from_ast(ast))
    extracted = Kinda.Wrapper.Extract.from_clang_ast(ast)
    manifest = %{extracted | functions: Enum.filter(extracted.functions, &candidate?/1), records: []}
    write_json!(Keyword.fetch!(opts, :declaration), Kinda.Wrapper.Generate.declaration_manifest(manifest, __MODULE__))

    write_json!(
      Keyword.fetch!(opts, :callback_bridge),
      Kinda.Wrapper.Generate.callback_bridge_manifest(manifest, __MODULE__)
    )
  end

  defp policy, do: :persistent_term.get({__MODULE__, :policy})
  defp member?(cat, name), do: policy() |> Map.get(cat, MapSet.new()) |> MapSet.member?(Atom.to_string(name))

  @impl true
  def generation_blocker_entries do
    for {cat, reason} <- [
          {"callback_bridge", :callback_bridge_required},
          {"manual_adapter", :manual_adapter},
          {"manual_runtime", :manual_runtime},
          {"exclude", :consumer_policy}
        ],
        name <- Map.get(policy(), cat, MapSet.new()),
        into: %{},
        do: {String.to_atom(name), reason}
  end

  @impl true
  def generation_blocked?(name), do: generation_blocker_reason(name) != nil

  @impl true
  def generation_blocker_reason(name) do
    cond do
      member?("callback_bridge", name) -> :callback_bridge_required
      member?("manual_adapter", name) -> :manual_adapter
      member?("manual_runtime", name) -> :manual_runtime
      member?("exclude", name) -> :consumer_policy
      true -> nil
    end
  end

  @impl true
  def callback_bridge_entries do
    for cat <- ~w(callback_bridge callback_runtime manual_adapter manual_runtime),
        name_str <- Map.get(policy(), cat, MapSet.new()),
        name = String.to_atom(name_str),
        bridge = callback_bridge(name),
        bridge != nil,
        into: %{},
        do: {name, bridge}
  end

  @impl true
  def callback_bridge?(name),
    do: Enum.any?(~w(callback_bridge callback_runtime manual_adapter manual_runtime), &member?(&1, name))

  @impl true
  def callback_bridge(name) do
    cond do
      member?("callback_runtime", name) ->
        decl = Map.fetch!(@runtime_declarations, name)

        CallbackBridge.runtime_backed(name,
          wrapper_name: Atom.to_string(decl.name),
          runtime: :dispatcher,
          scheduler: :foreign_thread,
          owner: :beam_process,
          destructor: :native_owner,
          lifetime: :native_owner,
          timeout_ms: 30_000,
          facets: @default_facets
        )

      member?("manual_adapter", name) or member?("manual_runtime", name) ->
        spec = Map.fetch!(@manual_bridges, name)
        facets = if spec.runtime == :native_collector, do: @collector_facets, else: @default_facets

        CallbackBridge.runtime_backed(name,
          wrapper_name: spec.wrapper_name,
          runtime: spec.runtime,
          scheduler: spec.scheduler,
          owner: spec.owner,
          destructor: spec.destructor,
          lifetime: spec.lifetime,
          timeout_ms: nil,
          facets: facets
        )

      member?("callback_bridge", name) ->
        CallbackBridge.required(name, facets: @default_facets)

      true ->
        nil
    end
  end

  @impl true
  def variants(name) do
    name_str = Atom.to_string(name)

    cond do
      member?("callback_runtime", name) ->
        %{name: wrapper, params: params} = Map.fetch!(@runtime_declarations, name)
        [{:runtime, wrapper, params}]

      generation_blocker_reason(name) != nil ->
        []

      String.ends_with?(name_str, "GetChecked") or member?("diagnostics", name) ->
        [{:normal, name}, {:with_diagnostics, String.to_atom(name_str <> "WithDiagnostics")}]

      member?("dirty_cpu_io", name) ->
        [
          {:normal, name},
          {:dirty_io, String.to_atom(name_str <> "_dirty_io")},
          {:dirty_cpu, String.to_atom(name_str <> "_dirty_cpu")}
        ]

      true ->
        [{:normal, name}]
    end
  end

  @impl true
  def public_name({:runtime, name, _params}), do: name
  def public_name({_kind, name}), do: name
  @impl true
  def elixir_params({:runtime, _name, params}, _extracted), do: params
  def elixir_params({:with_diagnostics, _name}, params), do: [:context | params]
  def elixir_params({_kind, _name}, params), do: params
  @impl true
  def dirty({kind, _name}) when kind in [:with_diagnostics, :dirty_cpu], do: :dirty_cpu
  def dirty({:dirty_io, _name}), do: :dirty_io
  def dirty(_variant), do: false
  @impl true
  def doc(_variant, %Function{doc: doc}), do: doc
  @impl true
  def param_ctypes({:runtime, _name, _params}, _function), do: []
  def param_ctypes(_variant, %Function{param_ctypes: param_ctypes}), do: param_ctypes
  @impl true
  def return_ctype({:runtime, _name, _params}, _function), do: nil
  def return_ctype(_variant, %Function{return_ctype: return_ctype}), do: return_ctype
  @impl true
  def typespec_params(_variant, _function), do: nil
  @impl true
  def typespec_return(_variant, _function), do: nil

  defp policy_from_ast(ast) do
    ast
    |> collect_enum_constants()
    |> Enum.reduce(%{}, fn marker, acc ->
      case Enum.find_value(@policy_markers, fn {prefix, cat} ->
             if String.starts_with?(marker, prefix) and marker != prefix,
               do: {cat, String.replace_prefix(marker, prefix, "")}
           end) do
        {cat, name} -> Map.update(acc, cat, MapSet.new([name]), &MapSet.put(&1, name))
        nil -> acc
      end
    end)
  end

  defp collect_enum_constants(nodes) when is_list(nodes), do: Enum.flat_map(nodes, &collect_enum_constants/1)

  defp collect_enum_constants(%{"kind" => "EnumConstantDecl", "name" => name} = node),
    do: [name | collect_enum_constants(Map.get(node, "inner", []))]

  defp collect_enum_constants(%{} = node), do: collect_enum_constants(Map.get(node, "inner", []))
  defp collect_enum_constants(_node), do: []

  defp candidate?(%{name: name}), do: String.starts_with?(name, "mlir") or String.starts_with?(name, "beaver")

  defp write_json!(path, data) do
    path = Path.expand(path)
    File.mkdir_p!(Path.dirname(path))
    File.write!(path, JSON.encode!(data))
  end
end

Beaver.CAPI.ManifestGenerator.run(opts)
