defmodule Beaver.Core.DSL do
  @moduledoc """
  Beaver 2.0 L3 zero-pointer SSA builder and `>>>` macro frontend targeting
  `Beaver.Core.BVIR` (RFC 0001 Phase 2).

  Preserves Beaver's signature `op(args) >>> type` ergonomics without requiring
  an `MlirContext`, raw native pointers, or manual destruction ordering.

  ## Example

      import Beaver.Core.DSL

      mod =
        bvir_module "demo" do
          bvir_fn "add_ten", [a: :i64, b: :i64], :i64 do
            c10 = const_int(10) >>> :i64
            sum = add(a, b) >>> :i64
            out = add(sum, c10) >>> :i64
            ret(out)
          end
        end
  """

  alias Beaver.Core.BVIR

  @doc "Functional builder: creates an empty Arena function map with entry block `0`."
  @spec new_function(String.t(), [atom() | tuple()], [atom() | tuple()]) :: map()
  def new_function(name, param_types, ret_types) when is_binary(name) do
    {params, value_types} =
      param_types
      |> Enum.with_index()
      |> Enum.map_reduce([], fn {ty, idx}, acc -> {{idx, ty}, acc ++ [ty]} end)

    entry = %{id: 0, params: params, ops: [], terminator: :unreachable}

    %{
      name: name,
      params: params,
      ret_types: ret_types,
      value_types: value_types,
      ops: [],
      blocks: [entry]
    }
  end

  @doc "Adds a new basic block to a function builder and returns `{block_id, param_val_ids, func}`."
  @spec add_block(map(), [atom() | tuple()]) :: {non_neg_integer(), [non_neg_integer()], map()}
  def add_block(func, param_types \\ []) do
    bid = length(func.blocks)
    base_vid = length(func.value_types)

    params =
      param_types
      |> Enum.with_index()
      |> Enum.map(fn {ty, i} -> {base_vid + i, ty} end)

    block = %{id: bid, params: params, ops: [], terminator: :unreachable}

    next = %{
      func
      | value_types: func.value_types ++ param_types,
        blocks: func.blocks ++ [block]
    }

    {bid, Enum.map(params, &elem(&1, 0)), next}
  end

  @doc "Appends an op to `block_id` and returns `{result_val_ids, func}`."
  @spec push_op(map(), non_neg_integer(), atom() | tuple(), [non_neg_integer()], [atom() | tuple()]) ::
          {[non_neg_integer()], map()}
  def push_op(func, block_id, kind, operands, result_types) do
    oid = length(func.ops)
    base_vid = length(func.value_types)
    results = Enum.map(0..(length(result_types) - 1)//1, &(base_vid + &1))
    op = %{id: oid, kind: kind, operands: operands, results: results, result_types: result_types}

    blocks =
      List.update_at(func.blocks, block_id, fn blk ->
        %{blk | ops: blk.ops ++ [oid]}
      end)

    next = %{
      func
      | value_types: func.value_types ++ result_types,
        ops: func.ops ++ [op],
        blocks: blocks
    }

    {results, next}
  end

  @doc "Sets the terminator of `block_id`."
  @spec set_terminator(map(), non_neg_integer(), term()) :: map()
  def set_terminator(func, block_id, terminator) do
    blocks = List.update_at(func.blocks, block_id, &%{&1 | terminator: terminator})
    %{func | blocks: blocks}
  end

  @doc "Builds a module map and encodes it directly to `BVIR1`."
  @spec encode_module(String.t(), [map()]) :: binary()
  def encode_module(name, functions), do: BVIR.encode(%{name: name, functions: functions})

  @doc "Declarative block macro producing a `%{name: name, functions: [...]}` module map."
  defmacro bvir_module(name, do: block) do
    exprs =
      case block do
        {:__block__, _, list} -> list
        single -> [single]
      end

    quote do
      %{name: unquote(name), functions: [unquote_splicing(exprs)]}
    end
  end

  @doc """
  Declarative single-entry SSA function macro supporting Beaver's `op(args) >>> type` syntax.
  """
  defmacro bvir_fn(name, params, ret_type, do: body) do
    param_names = Enum.map(params, fn {pname, _ty} -> pname end)
    param_types = Enum.map(params, fn {_pname, ty} -> ty end)
    ret_types = if ret_type == :void, do: [], else: List.wrap(ret_type)

    stmts =
      case body do
        {:__block__, _, list} -> list
        single -> [single]
      end

    func_var = Macro.var(:__bvir_fn__, __MODULE__)
    param_bindings = bind_params(param_names)
    compiled_stmts = Enum.map(stmts, &compile_stmt(&1, func_var))

    quote do
      unquote(func_var) =
        unquote(__MODULE__).new_function(unquote(name), unquote(param_types), unquote(ret_types))

      unquote_splicing(param_bindings)
      unquote_splicing(compiled_stmts)
      unquote(func_var)
    end
  end

  defp bind_params(param_names) do
    param_names
    |> Enum.with_index()
    |> Enum.map(fn {pname, idx} ->
      quote do
        unquote(Macro.var(pname, nil)) = unquote(idx)
      end
    end)
  end

  defp compile_stmt({:=, _, [lhs, {:>>>, _, [call_ast, ty_ast]}]}, func_var) do
    {kind_ast, operands_ast} = parse_op_call(call_ast)

    quote do
      {[unquote(lhs)], unquote(func_var)} =
        unquote(__MODULE__).push_op(
          unquote(func_var),
          0,
          unquote(kind_ast),
          unquote(operands_ast),
          [unquote(ty_ast)]
        )
    end
  end

  defp compile_stmt({:safepoint_poll, _, [site_ast]}, func_var) do
    quote do
      {[], unquote(func_var)} =
        unquote(__MODULE__).push_op(unquote(func_var), 0, {:safepoint_poll, unquote(site_ast)}, [], [])
    end
  end

  defp compile_stmt({:ret, _, []}, func_var) do
    quote do
      unquote(func_var) = unquote(__MODULE__).set_terminator(unquote(func_var), 0, {:return, []})
    end
  end

  defp compile_stmt({:ret, _, [val_ast]}, func_var) do
    quote do
      unquote(func_var) = unquote(__MODULE__).set_terminator(unquote(func_var), 0, {:return, [unquote(val_ast)]})
    end
  end

  defp compile_stmt(other, _func_var) do
    raise ArgumentError, "unsupported statement in bvir_fn: #{Macro.to_string(other)}"
  end

  defp parse_op_call({:const_int, _, [val]}), do: {quote(do: {:const_int, unquote(val)}), []}
  defp parse_op_call({:const_bool, _, [val]}), do: {quote(do: {:const_bool, unquote(val)}), []}
  defp parse_op_call({:call, _, [callee, args]}), do: {quote(do: {:call, unquote(callee)}), args}
  defp parse_op_call({op, _, args}) when is_atom(op) and is_list(args), do: {op, args}
end
