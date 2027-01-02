defmodule CanonicalizeSlang do
  @moduledoc false
  use Beaver.Slang, name: "canonicalize_slang"
  alias Beaver.MLIR.{CAPI, Operation, PatternRewriter, RewriterBase, RewritePatternSet}
  alias Beaver.Pattern.Native.Program

  @pdl_add_to_addi """
  module {
    pdl.pattern @pdl_add_to_addi : benefit(1) {
      %t = pdl.type
      %lhs = pdl.operand : %t
      %rhs = pdl.operand : %t
      %op = pdl.operation "canonicalize_slang.pdl_add"(%lhs, %rhs : !pdl.value, !pdl.value) -> (%t : !pdl.type)
      pdl.rewrite %op {
        %new_op = pdl.operation "arith.addi"(%lhs, %rhs : !pdl.value, !pdl.value) -> (%t : !pdl.type)
        pdl.replace %op with %new_op
      }
    }
  }
  """

  @native_sub_program Program.new("canonicalize_slang.native_rsub",
                        operands: 2,
                        results: 1,
                        rewrite: {:replace_op, "arith.subi", operands: [1, 0]}
                      )

  def elim_identity(_pattern, op, rewriter, state) do
    input = CAPI.mlirOperationGetOperand(op, 0)
    base = PatternRewriter.as_base(rewriter)
    RewriterBase.replace_op(base, op, [input])
    {:ok, state}
  end

  def populate_double_neg(patterns, ctx) do
    RewritePatternSet.add(patterns, "canonicalize_slang.neg", &__MODULE__.elim_double_neg/4, ctx: ctx)
    :ok
  end

  def elim_double_neg(_pattern, op, rewriter, state) do
    input = CAPI.mlirOperationGetOperand(op, 0)

    if CAPI.beaver_raw_value_is_result(input.ref) do
      def_op = CAPI.mlirOpResultGetOwner(input)

      if Operation.name(def_op) == "canonicalize_slang.neg" do
        orig = CAPI.mlirOperationGetOperand(def_op, 0)
        base = PatternRewriter.as_base(rewriter)
        RewriterBase.replace_op(base, op, [orig])
        {:ok, state}
      else
        {:error, state}
      end
    else
      {:error, state}
    end
  end

  def pure_effects(_operation), do: :pure
  def write_effects(_operation), do: [:write]

  defop identity(value = any()),
    results: [any()],
    canonicalize: &__MODULE__.elim_identity/4

  defop neg(value = any()),
    results: [any()],
    interfaces: [memory_effects: &__MODULE__.pure_effects/1],
    canonicalize: &__MODULE__.populate_double_neg/2

  defop pdl_add(lhs = any(), rhs = any()),
    results: [any()],
    canonicalize: {:pdl, @pdl_add_to_addi}

  defop native_rsub(lhs = any(), rhs = any()),
    results: [any()],
    canonicalize: @native_sub_program

  defop dynamic_target(value = any()),
    results: [any()]

  defop scope(),
    regions: [body: :any],
    traits: [:recursive_memory_effects, :no_terminator]

  defop pure_leaf(),
    interfaces: [memory_effects: &__MODULE__.pure_effects/1]

  defop write_leaf(),
    interfaces: [memory_effects: &__MODULE__.write_effects/1]

  defops([
    {:table_id, [value: :i32], [out: :i32], [], [canonicalize: &__MODULE__.elim_identity/4]}
  ])
end
