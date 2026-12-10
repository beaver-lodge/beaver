defmodule Beaver.MLIR.IRBatch.DSL do
  @moduledoc """
  Compile-time block syntax sugar for threading an immutable `Beaver.MLIR.IRBatch.Builder`
  without repetitive `{val, b} = Builder.emit(b, ...)` plumbing.

  ## Statement Forms inside `ir_block/2`

  - `pattern <- expr` — emits a deferred `IRBatch.Expressions` value (or list/tuple of expressions)
    via `{pattern, b} = Beaver.MLIR.IRBatch.Builder.emit(b, expr)`.
  - `pattern <~ call(args...)` — threads the current builder as the first argument to a
    `{value, builder}` helper (e.g. `StructLayout.load_fields/4`, `Builder.if_else/6`,
    `Builder.loop/6`, `Builder.constants/3`, `Builder.call/4`).
  - `var = elixir_expr` — plain Elixir local binding (does not touch the builder).
  - `call(args...)` — threads the current builder as the first argument to a `builder -> builder`
    statement (e.g. `store/3`, `StructLayout.store_fields/4`, `end_block/2`, `ret/2`, `guard/4`).

  ## Example

      import Beaver.MLIR.IRBatch.DSL
      import Beaver.MLIR.IRBatch.Expressions

      b =
        ir_block b do
          [ptr, len] <~ Frame.load_fields(:frame, [:ptr, :len])
          next_len <- add(len, int(1))
          Frame.store_fields(:frame, len: next_len)
          ret(next_len)
        end
  """

  @doc """
  Threads an `IRBatch.Builder` variable through a sequence of IR emission statements, returning
  the updated builder.
  """
  defmacro ir_block(builder_expr, do: body) do
    stmts =
      case body do
        {:__block__, _, list} -> list
        single -> [single]
      end

    b_var = Macro.unique_var(:ir_builder, __MODULE__)
    expanded = Enum.map(stmts, &rewrite_stmt(&1, b_var))

    quote do
      unquote(b_var) = unquote(builder_expr)
      unquote_splicing(expanded)
      unquote(b_var)
    end
  end

  defp rewrite_stmt({:<-, meta, [pattern, expr]}, b_var) do
    quote line: Keyword.get(meta, :line, 0) do
      {unquote(pattern), unquote(b_var)} = Beaver.MLIR.IRBatch.Builder.emit(unquote(b_var), unquote(expr))
    end
  end

  defp rewrite_stmt({:<~, meta, [pattern, call_ast]}, b_var) do
    threaded = inject_first_arg!(call_ast, b_var)

    quote line: Keyword.get(meta, :line, 0) do
      {unquote(pattern), unquote(b_var)} = unquote(threaded)
    end
  end

  defp rewrite_stmt({:=, _, _} = assign_ast, _b_var), do: assign_ast

  defp rewrite_stmt(call_ast, b_var) do
    threaded = inject_first_arg!(call_ast, b_var)

    quote do
      unquote(b_var) = unquote(threaded)
    end
  end

  defp inject_first_arg!({callee, meta, args}, b_var) when is_list(args) do
    {callee, meta, [b_var | args]}
  end

  defp inject_first_arg!({callee, meta, nil}, b_var) do
    {callee, meta, [b_var]}
  end

  defp inject_first_arg!(other, _b_var) do
    raise ArgumentError, "ir_block expected a function call to thread builder into, got: #{Macro.to_string(other)}"
  end
end
