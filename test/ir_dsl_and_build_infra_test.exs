defmodule Beaver.IRDSLAndBuildInfraTest do
  use ExUnit.Case, async: true

  alias Beaver.Build.{ArtifactCache, Metrics}
  alias Beaver.MLIR
  alias Beaver.MLIR.{Context, IRBatch, Module, StructLayout}
  alias Beaver.MLIR.IRBatch.{Builder, DSL, Expressions, Globals}
  alias Beaver.MLIR.LLVM.Attrs
  alias Beaver.MLIR.Target.LLVMIR

  defmodule FrameLayout do
    use Beaver.MLIR.StructLayout,
      fields: [ptr: :ptr, len: :i64, flags: :i32]
  end

  test "StructLayout generates LLVM struct types and symbolic field load/store helpers" do
    assert FrameLayout.type() == "!llvm.struct<(!llvm.ptr, i64, i32)>"
    assert FrameLayout.field_names() == [:ptr, :len, :flags]
    assert FrameLayout.field_index!(:len) == 1
    assert FrameLayout.field_type!(:flags) == :i32

    packed = StructLayout.new([tag: :i8, value: :i64], packed: true)
    assert packed.type == "!llvm.struct<packed (i8, i64)>"

    named = StructLayout.new([a: :i64, b: :ptr], name: "demo.pair")
    assert named.type == ~s|!llvm.struct<"demo.pair", (i64, !llvm.ptr)>|

    assert_raise ArgumentError, ~r/duplicate struct field/, fn ->
      StructLayout.new(a: :i64, a: :i32)
    end

    assert_raise ArgumentError, ~r/unknown struct field/, fn ->
      FrameLayout.field_index!(:missing)
    end

    # Verify both Builder API and raw spec API produce valid MLIR.
    b =
      Builder.new()
      |> Builder.start_block(:entry)

    {[ptr, len], b} = FrameLayout.load_fields(b, :frame, [:ptr, :len])
    {next_len, b} = Builder.emit(b, Expressions.add(len, Expressions.int(1)))
    b = FrameLayout.store_fields(b, :frame, ptr: ptr, len: next_len)
    b = Expressions.ret(b, next_len)

    fn_builder = %{
      name: "bump_len",
      inputs: [frame: :ptr],
      results: [:i64],
      attributes: Attrs.func(linkage: :internal, inline: :cold, nounwind: true),
      blocks: Builder.finish(b)
    }

    fn_raw = %{
      name: "copy_raw",
      inputs: [src: :ptr, dst: :ptr],
      results: [:i64],
      attributes: Attrs.func(linkage: :linkonce_odr, memory: :argmem_readwrite),
      blocks: [
        %{
          name: :entry,
          body:
            FrameLayout.load_specs(:src, p: :ptr, n: :len, f: :flags) ++
              FrameLayout.store_specs(:dst, ptr: :p, len: :n, flags: :f) ++
              [%{name: "func.return", operands: [:n], results: [], attributes: [], bind: nil}]
        }
      ]
    }

    Context.with_context(fn ctx ->
      Module.with_module(IRBatch.build_module!(ctx, [fn_builder, fn_raw]), fn module ->
        text = MLIR.to_string(module)
        assert text =~ "llvm.getelementptr"
        assert text =~ "#llvm.linkage<linkonce_odr>"
        assert text =~ "nounwind"
      end)
    end)
  end

  test "LLVM.Attrs builds orthogonal function attributes and rejects invalid values" do
    attrs = Attrs.func(linkage: :weak_odr, inline: :always, memory: :read_only, nounwind: true, calling_conv: :fastcc)
    assert attrs[:"llvm.linkage"] == {:parse, "#llvm.linkage<weak_odr>"}
    assert attrs[:"llvm.cconv"] == {:parse, "#llvm.cconv<fastcc>"}
    assert {:parse, mem_str} = attrs[:"llvm.memory_effects"]
    assert mem_str =~ "argMem = read"
    assert attrs[:"llvm.passthrough"] == {:parse, ~s(["alwaysinline", "nounwind"])}

    assert_raise ArgumentError, fn -> Attrs.linkage(:bogus) end
    assert_raise ArgumentError, fn -> Attrs.memory_effects(:bogus) end
    assert_raise ArgumentError, fn -> Attrs.func(inline: :bogus) end
  end

  test "IRBatch.Globals builds verified bytes, int_array, zeroed, and ptr_table globals" do
    specs = [
      Globals.bytes("msg", "hello\0", alignment: 1),
      Globals.int_array("weights", :i64, [10, 20, 30]),
      Globals.zeroed("scratch", "!llvm.array<4 x i64>", alignment: 8),
      Globals.ptr_table("table", ["msg", "weights"])
    ]

    Context.with_context(fn ctx ->
      Module.with_module(IRBatch.build_module!(ctx, specs), fn module ->
        text = MLIR.to_string(module)
        assert text =~ "@msg"
        assert text =~ "@weights"
        assert text =~ "@scratch"
        assert text =~ "@table"
        assert {:ok, obj} = LLVMIR.compile_object(module, opt_level: 1)
        assert is_binary(obj) and byte_size(obj) > 0
      end)
    end)
  end

  test "IRBatch.DSL ir_block, Builder.if_else, Builder.loop, and Expressions shorthands build verified MLIR" do
    import DSL
    import Expressions

    sum_spec =
      function("sum_to", [n: :i64, frame: :ptr], :i64, fn b ->
        ir_block b do
          [c0, c1] <~ Builder.constants([{:i64, 0}, {:i64, 1}])
          [ptr, len] <~ FrameLayout.load_fields(:frame, [:ptr, :len])
          addr_int <- p2i(ptr)
          masked <- band(addr_int, int(7))
          is_aligned <- cmp(:eq, masked, c0)

          [bonus]
          <~ Builder.if_else(
            is_aligned,
            [:i64],
            fn tb -> {add(len, c1), tb} end,
            fn eb -> {len, eb} end
          )

          [total]
          <~ Builder.loop([c0, bonus], [:i64, :i64], [:i64], fn [i, acc], ctl, lb ->
            ir_block lb do
              done <- cmp(:sge, i, :n)
              Builder.end_block({:cond_br, done, {ctl.exit, [acc]}, :body})
              Builder.start_block(:body)
              next_i <- add(i, c1)
              next_acc <- add(acc, i)
              Builder.end_block(ctl.continue.([next_i, next_acc]))
            end
          end)

          ret(total)
        end
      end)

    Context.with_context(fn ctx ->
      Module.with_module(IRBatch.build_module!(ctx, [sum_spec]), fn module ->
        text = MLIR.to_string(module)
        assert text =~ "llvm.ptrtoint"
        assert text =~ "arith.andi"
        assert text =~ "cf.cond_br"
      end)
    end)
  end

  test "ArtifactCache.module_fingerprint/app_fingerprint and Build.Metrics summarize reports" do
    fp1 = ArtifactCache.module_fingerprint([Beaver.MLIR.CFG, Beaver.MLIR.StructLayout])
    fp2 = ArtifactCache.module_fingerprint([Beaver.MLIR.StructLayout, Beaver.MLIR.CFG])
    fp3 = ArtifactCache.module_fingerprint([Beaver.MLIR.CFG, Beaver.MLIR.StructLayout], extra: :v2)

    assert fp1 == fp2
    assert byte_size(fp1) == 64
    assert fp1 != fp3

    app_fp = ArtifactCache.app_fingerprint(:beaver, prefix: Beaver.MLIR.LLVM)
    assert byte_size(app_fp) == 64
    assert app_fp == ArtifactCache.app_fingerprint(:beaver, prefix: [Beaver.MLIR.LLVM])

    excluded_fp = ArtifactCache.app_fingerprint(:beaver, prefix: Beaver.MLIR.LLVM, exclude: [Beaver.MLIR.LLVM.Attrs])
    assert excluded_fp != app_fp

    tmp = Path.join(System.tmp_dir!(), "beaver-metrics-#{System.unique_integer([:positive])}.bin")
    File.write!(tmp, <<1, 2, 3, 4, 5>>)

    try do
      reports = [
        %{
          elapsed_ms: 12.5,
          units: [
            [
              "u0",
              %{"cache_hit" => true, "object_bytes" => 100, "build" => %{"translate_ms" => 0.0, "optimize_ms" => 0.0}}
            ],
            [
              "u1",
              %{
                "cache_hit" => false,
                "object_bytes" => 250,
                "build" => %{"translate_ms" => 1.5, "optimize_ms" => 4.0, "codegen_ms" => 3.5, "split_ms" => 1.0}
              }
            ]
          ]
        },
        %{
          elapsed_ms: 7.5,
          units: [
            ["u2", %{"cache_hit" => true, "object_bytes" => 150, "build" => %{"emit_ms" => 0.5}}]
          ]
        }
      ]

      summary = Metrics.summarize_batch(reports, artifact_path: tmp)
      assert summary.programs == 2
      assert summary.elapsed_ms == 20.0
      assert summary.units_total == 3
      assert summary.cache_hits == 2
      assert summary.cache_misses == 1
      assert_in_delta summary.cache_hit_rate, 2 / 3, 1.0e-6
      assert summary.object_bytes == 500
      assert summary.artifact_bytes == 5
      assert_in_delta summary.phases.translate_ms, 1.5, 1.0e-6
      assert_in_delta summary.phases.optimize_ms, 4.0, 1.0e-6
      assert_in_delta summary.phases.codegen_ms, 3.5, 1.0e-6
      assert_in_delta summary.phases.split_ms, 1.0, 1.0e-6
      assert_in_delta summary.phases.emit_ms, 0.5, 1.0e-6

      single = Metrics.summarize_program(hd(reports))
      assert single.programs == 1
      assert single.units_total == 2
      assert single.artifact_bytes == nil
    after
      File.rm(tmp)
    end
  end
end
