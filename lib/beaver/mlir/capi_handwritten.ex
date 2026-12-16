defmodule Beaver.MLIR.CAPI.Handwritten do
  @moduledoc false

  # Arity is shared by each declaration group; the public and raw surfaces use
  # this same table, so their exports cannot drift apart.
  @functions for {arity, names} <- [{4, ~w(
        execution_worker execution_dirty execution_auto
        type_converter_add_conversion_map conversion_populate_structural
        type_converter_reply_callback type_converter_reply_types type_converter_reply_values optimization_remarks_attach
        safepoint_repair_dominance
      )}, {2, ~w(
        analysis_invalidate analysis_mutation transform_prepare pdl_pattern_add
        callback_reply cuda_module_get_function cuda_memcpy_htod cuda_memcpy_dtoh
        transform_state_payload_ops transform_state_payload_values transform_state_params
        context_attach_diagnostic_handler
        mlir_type_of_enif_obj read_opaque_ptr
        type_parse string_attr op_get_attr op_has_attr op_get_attr_value
        op_remove_attr op_remove_discardable_attr op_blocks entity_is_null
      )}, {3, ~w(
        callback_reply_code cuda_func_set_attribute cuda_memcpy_dtod compile_llvm_ir_to_ptx
        extract_function_module split_mlir_module safepoint_analyze batch_live_out
        conversion_target_add_static jit_invoke_with_terms jit_invoke_with_terms_cpu_bound
        jit_invoke_with_terms_io_bound type_converter_reply_value
        type_is_dynamic_named op_set_attr entity_equal
      )}, {1, ~w(
        analysis_create analysis_close transform_close find_non_dominating_uses
        executor_snapshot executor_release
        action_tracing_drain
        action_tracing_detach cuda_device_name cuda_device_compute_capability cuda_module_load cuda_module_unload
        cuda_mem_alloc cuda_mem_free triton_register_dialects external_interface_release
        translate_module_to_llvm_ir operation_inventory conversion_target_create conversion_target_destroy
        deallocate_opaque_ptr enif_signatures get_string_ref jit_register_enif
        memref_type_get_strides_and_offset registered_dialects registered_ops string_printer_flush
        to_string_AffineMap to_string_Attribute to_string_Diagnostic to_string_Identifier to_string_Location
        to_string_OpPassManager to_string_Operation to_string_OperationBytecode to_string_OperationGeneric
        to_string_OperationSpecialized to_string_StringRef to_string_Type to_string_Value type_converter_destroy
        unranked_memref_descriptor_deallocate_with_c unranked_memref_descriptor_deallocate_with_enif
        unranked_memref_descriptor_empty unranked_memref_descriptor_get_offset unranked_memref_descriptor_get_rank
        unranked_memref_descriptor_get_sizes unranked_memref_descriptor_get_strides
        value_identity block_identity op_identity context_identity op_name
        value_is_result value_is_argument value_owner value_owner_block value_parent_block
        value_type_string type_to_string_fast attr_value
        block_ops block_args block_first_op block_terminator
        op_operands op_results op_successors op_block op_next op_parent
        value_uses value_has_uses op_operand_owner op_operand_number attr_dense_i64_values
      )}, {5, ~w(
        action_tracing_attach safepoint_lower_resumable find_ops
      )}, {0, ~w(
        execution_build_mode execution_clock llvm_host_target
        cuda_available cuda_device_count cuda_synchronize triton_register_passes peak_rss process_cpu_time
        enif_functions get_null_ptr string_printer_callback type_converter_create
      )}, {9, ~w(
        cuda_launch_kernel
      )}, {7, ~w(
        infer_return_types infer_return_type_components
      )}, {10, ~w(
        compile_to_object link_to_object
      )}, {12, ~w(
        compile_to_objects link_to_objects
      )}, {6, ~w(
        declarative_pattern_add
      )}], name <- names, do: {String.to_atom("beaver_raw_" <> name), arity}

  @doc false
  def functions, do: @functions
end
