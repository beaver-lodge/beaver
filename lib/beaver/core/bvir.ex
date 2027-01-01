defmodule Beaver.Core.BVIR do
  @moduledoc """
  Pure-Elixir encoder and decoder for the Beaver 2.0 compact Binary IR v1 (`BVIR1`)
  wire format shared with MoonBit `beaver-core` (`core/bvir/bvir.mbt`).

  Zero NIF, zero MLIR, and zero LLVM dependencies.
  """

  @magic "BVIR1"
  @version 1

  @ty_to_tag %{
    void: 0,
    i1: 1,
    i8: 2,
    i16: 3,
    i32: 4,
    i64: 5,
    f32: 6,
    f64: 7,
    ptr: 8
  }

  @tag_to_ty Map.new(@ty_to_tag, fn {k, v} -> {v, k} end)

  @simple_op_to_tag %{
    add: 3,
    sub: 4,
    mul: 5,
    sdiv: 6,
    srem: 7,
    band: 8,
    bor: 9,
    bxor: 10,
    cmp_eq: 11,
    cmp_lt: 12,
    cmp_le: 13,
    cmp_gt: 14,
    cmp_ge: 15,
    store: 20
  }

  @tag_to_simple_op Map.new(@simple_op_to_tag, fn {k, v} -> {v, k} end)

  @doc "Encodes an Elixir module map into a `BVIR1` binary."
  @spec encode(map()) :: binary()
  def encode(%{name: name, functions: functions}) when is_binary(name) and is_list(functions) do
    IO.iodata_to_binary([
      @magic,
      <<@version::16-big-unsigned, 0::16-big-unsigned>>,
      enc_str(name),
      <<length(functions)::32-big-unsigned>>,
      Enum.map(functions, &enc_function/1)
    ])
  end

  @doc "Decodes a `BVIR1` binary into an Elixir module map."
  @spec decode(binary()) :: {:ok, map()} | {:error, String.t()}
  def decode(<<@magic, @version::16-big-unsigned, _flags::16-big-unsigned, rest::binary>>) do
    with {:ok, name, rest} <- dec_str(rest),
         {:ok, nfuncs, rest} <- dec_u32(rest),
         {:ok, functions, <<>>} <- dec_list(rest, nfuncs, &dec_function/1) do
      {:ok, %{name: name, functions: functions}}
    else
      {:ok, _funcs, trailing} when is_binary(trailing) ->
        {:error, "trailing bytes in BVIR1 payload: #{byte_size(trailing)}"}

      {:error, _} = err ->
        err
    end
  end

  def decode(<<@magic, version::16-big-unsigned, _::binary>>),
    do: {:error, "unsupported BVIR1 version #{version}"}

  def decode(_), do: {:error, "invalid BVIR1 magic header"}

  @doc "Encodes a primitive ABI type atom into its `BVIR1` wire tag byte."
  @spec type_tag(atom()) :: non_neg_integer()
  def type_tag(ty) when is_atom(ty), do: Map.fetch!(@ty_to_tag, ty)

  # --- Encoding helpers ---

  defp enc_function(func) do
    params = Map.fetch!(func, :params)
    ret_types = Map.fetch!(func, :ret_types)
    value_types = Map.fetch!(func, :value_types)
    ops = Map.fetch!(func, :ops)
    blocks = Map.fetch!(func, :blocks)

    [
      enc_str(Map.fetch!(func, :name)),
      <<length(params)::32-big-unsigned>>,
      Enum.map(params, fn {vid, ty} -> [<<vid::32-big-unsigned>>, enc_ty(ty)] end),
      <<length(ret_types)::32-big-unsigned>>,
      Enum.map(ret_types, &enc_ty/1),
      <<length(value_types)::32-big-unsigned>>,
      Enum.map(value_types, &enc_ty/1),
      <<length(ops)::32-big-unsigned>>,
      Enum.map(ops, &enc_op/1),
      <<length(blocks)::32-big-unsigned>>,
      Enum.map(blocks, &enc_block/1)
    ]
  end

  defp enc_op(%{id: oid, kind: kind, operands: operands, results: results, result_types: rtypes}) do
    paired_results = Enum.zip(results, rtypes)

    [
      <<oid::32-big-unsigned>>,
      enc_op_kind(kind),
      <<length(operands)::32-big-unsigned>>,
      Enum.map(operands, &<<&1::32-big-unsigned>>),
      <<length(paired_results)::32-big-unsigned>>,
      Enum.map(paired_results, fn {vid, ty} -> [<<vid::32-big-unsigned>>, enc_ty(ty)] end)
    ]
  end

  defp enc_block(%{id: bid, params: params, ops: ops, terminator: term}) do
    [
      <<bid::32-big-unsigned>>,
      <<length(params)::32-big-unsigned>>,
      Enum.map(params, fn {vid, ty} -> [<<vid::32-big-unsigned>>, enc_ty(ty)] end),
      <<length(ops)::32-big-unsigned>>,
      Enum.map(ops, &<<&1::32-big-unsigned>>),
      enc_terminator(term)
    ]
  end

  defp enc_terminator({:jump, target, args}), do: [<<0>>, enc_edge(target, args)]

  defp enc_terminator({:branch, cond_id, {t_target, t_args}, {f_target, f_args}}),
    do: [<<1, cond_id::32-big-unsigned>>, enc_edge(t_target, t_args), enc_edge(f_target, f_args)]

  defp enc_terminator({:return, vals}),
    do: [<<2, length(vals)::32-big-unsigned>>, Enum.map(vals, &<<&1::32-big-unsigned>>)]

  defp enc_terminator(:unreachable), do: <<3>>

  defp enc_edge(target, args),
    do: [<<target::32-big-unsigned, length(args)::32-big-unsigned>>, Enum.map(args, &<<&1::32-big-unsigned>>)]

  defp enc_ty({:struct, name}) when is_binary(name), do: [<<9>>, enc_str(name)]
  defp enc_ty(ty) when is_atom(ty), do: <<Map.fetch!(@ty_to_tag, ty)>>

  defp enc_op_kind({:const_int, v}) when is_integer(v), do: <<1, v::64-big-signed>>
  defp enc_op_kind({:const_bool, true}), do: <<2, 1>>
  defp enc_op_kind({:const_bool, false}), do: <<2, 0>>
  defp enc_op_kind({:call, callee}) when is_binary(callee), do: [<<16>>, enc_str(callee)]
  defp enc_op_kind({:safepoint_poll, site}) when is_integer(site), do: <<17, site::32-big-unsigned>>
  defp enc_op_kind({:alloca, ty}), do: [<<18>>, enc_ty(ty)]
  defp enc_op_kind({:load, ty}), do: [<<19>>, enc_ty(ty)]
  defp enc_op_kind({:custom, name}) when is_binary(name), do: [<<21>>, enc_str(name)]
  defp enc_op_kind(op) when is_atom(op), do: <<Map.fetch!(@simple_op_to_tag, op)>>

  defp enc_str(s) when is_binary(s), do: [<<byte_size(s)::32-big-unsigned>>, s]

  # --- Decoding helpers ---

  defp dec_function(bin) do
    with {:ok, name, bin} <- dec_str(bin),
         {:ok, nparams, bin} <- dec_u32(bin),
         {:ok, params, bin} <- dec_list(bin, nparams, &dec_val_ty/1),
         {:ok, nrets, bin} <- dec_u32(bin),
         {:ok, ret_types, bin} <- dec_list(bin, nrets, &dec_ty/1),
         {:ok, nvals, bin} <- dec_u32(bin),
         {:ok, value_types, bin} <- dec_list(bin, nvals, &dec_ty/1),
         {:ok, nops, bin} <- dec_u32(bin),
         {:ok, ops, bin} <- dec_list(bin, nops, &dec_op/1),
         {:ok, nblocks, bin} <- dec_u32(bin),
         {:ok, blocks, bin} <- dec_list(bin, nblocks, &dec_block/1) do
      {:ok,
       %{
         name: name,
         params: params,
         ret_types: ret_types,
         value_types: value_types,
         ops: ops,
         blocks: blocks
       }, bin}
    end
  end

  defp dec_op(bin) do
    with {:ok, oid, bin} <- dec_u32(bin),
         {:ok, kind, bin} <- dec_op_kind(bin),
         {:ok, noperands, bin} <- dec_u32(bin),
         {:ok, operands, bin} <- dec_list(bin, noperands, &dec_u32/1),
         {:ok, nres, bin} <- dec_u32(bin),
         {:ok, res_pairs, bin} <- dec_list(bin, nres, &dec_val_ty/1) do
      {results, rtypes} = Enum.unzip(res_pairs)
      {:ok, %{id: oid, kind: kind, operands: operands, results: results, result_types: rtypes}, bin}
    end
  end

  defp dec_block(bin) do
    with {:ok, bid, bin} <- dec_u32(bin),
         {:ok, nbparams, bin} <- dec_u32(bin),
         {:ok, params, bin} <- dec_list(bin, nbparams, &dec_val_ty/1),
         {:ok, nbops, bin} <- dec_u32(bin),
         {:ok, ops, bin} <- dec_list(bin, nbops, &dec_u32/1),
         {:ok, term, bin} <- dec_terminator(bin) do
      {:ok, %{id: bid, params: params, ops: ops, terminator: term}, bin}
    end
  end

  defp dec_terminator(<<0, rest::binary>>) do
    with {:ok, {target, args}, rest} <- dec_edge(rest), do: {:ok, {:jump, target, args}, rest}
  end

  defp dec_terminator(<<1, cond_id::32-big-unsigned, rest::binary>>) do
    with {:ok, t_edge, rest} <- dec_edge(rest),
         {:ok, f_edge, rest} <- dec_edge(rest) do
      {:ok, {:branch, cond_id, t_edge, f_edge}, rest}
    end
  end

  defp dec_terminator(<<2, nr::32-big-unsigned, rest::binary>>) do
    with {:ok, vals, rest} <- dec_list(rest, nr, &dec_u32/1), do: {:ok, {:return, vals}, rest}
  end

  defp dec_terminator(<<3, rest::binary>>), do: {:ok, :unreachable, rest}
  defp dec_terminator(_), do: {:error, "invalid BVIR1 terminator"}

  defp dec_edge(<<target::32-big-unsigned, n::32-big-unsigned, rest::binary>>) do
    with {:ok, args, rest} <- dec_list(rest, n, &dec_u32/1), do: {:ok, {target, args}, rest}
  end

  defp dec_edge(_), do: {:error, "truncated BVIR1 edge"}

  defp dec_val_ty(<<vid::32-big-unsigned, rest::binary>>) do
    with {:ok, ty, rest} <- dec_ty(rest), do: {:ok, {vid, ty}, rest}
  end

  defp dec_val_ty(_), do: {:error, "truncated BVIR1 value/type pair"}

  defp dec_ty(<<9, rest::binary>>) do
    with {:ok, name, rest} <- dec_str(rest), do: {:ok, {:struct, name}, rest}
  end

  defp dec_ty(<<tag, rest::binary>>) do
    case Map.fetch(@tag_to_ty, tag) do
      {:ok, ty} -> {:ok, ty, rest}
      :error -> {:error, "unknown BVIR1 type tag #{tag}"}
    end
  end

  defp dec_ty(_), do: {:error, "truncated BVIR1 type"}

  defp dec_op_kind(<<1, v::64-big-signed, rest::binary>>), do: {:ok, {:const_int, v}, rest}
  defp dec_op_kind(<<2, b, rest::binary>>), do: {:ok, {:const_bool, b != 0}, rest}

  defp dec_op_kind(<<16, rest::binary>>) do
    with {:ok, callee, rest} <- dec_str(rest), do: {:ok, {:call, callee}, rest}
  end

  defp dec_op_kind(<<17, site::32-big-unsigned, rest::binary>>), do: {:ok, {:safepoint_poll, site}, rest}

  defp dec_op_kind(<<18, rest::binary>>) do
    with {:ok, ty, rest} <- dec_ty(rest), do: {:ok, {:alloca, ty}, rest}
  end

  defp dec_op_kind(<<19, rest::binary>>) do
    with {:ok, ty, rest} <- dec_ty(rest), do: {:ok, {:load, ty}, rest}
  end

  defp dec_op_kind(<<21, rest::binary>>) do
    with {:ok, name, rest} <- dec_str(rest), do: {:ok, {:custom, name}, rest}
  end

  defp dec_op_kind(<<tag, rest::binary>>) do
    case Map.fetch(@tag_to_simple_op, tag) do
      {:ok, op} -> {:ok, op, rest}
      :error -> {:error, "unknown BVIR1 op tag #{tag}"}
    end
  end

  defp dec_op_kind(_), do: {:error, "truncated BVIR1 op kind"}

  defp dec_u32(<<v::32-big-unsigned, rest::binary>>), do: {:ok, v, rest}
  defp dec_u32(_), do: {:error, "truncated BVIR1 u32"}

  defp dec_str(<<len::32-big-unsigned, s::binary-size(len), rest::binary>>), do: {:ok, s, rest}
  defp dec_str(_), do: {:error, "truncated BVIR1 string"}

  defp dec_list(bin, 0, _fun), do: {:ok, [], bin}

  defp dec_list(bin, count, fun) when count > 0 do
    do_dec_list(bin, count, fun, [])
  end

  defp do_dec_list(bin, 0, _fun, acc), do: {:ok, Enum.reverse(acc), bin}

  defp do_dec_list(bin, remaining, fun, acc) do
    case fun.(bin) do
      {:ok, item, rest} -> do_dec_list(rest, remaining - 1, fun, [item | acc])
      {:error, _} = err -> err
    end
  end
end
