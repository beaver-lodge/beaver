defmodule Beaver.ParallelCompileTest do
  use ExUnit.Case, async: true
  alias Beaver.Build.ArtifactCache
  alias Beaver.MLIR
  alias Beaver.MLIR.{Context, Module, Target.LLVMIR}

  @llvm_multi_fn_mlir """
  module {
    llvm.func internal @helper(%x: i64) -> i64 {
      %c1 = llvm.mlir.constant(1 : i64) : i64
      %r = llvm.add %x, %c1 : i64
      llvm.return %r : i64
    }
    llvm.func @fn_a(%x: i64) -> i64 {
      %r = llvm.call @helper(%x) : (i64) -> i64
      llvm.return %r : i64
    }
    llvm.func @fn_b(%x: i64) -> i64 {
      %r = llvm.call @helper(%x) : (i64) -> i64
      %r2 = llvm.add %r, %x : i64
      llvm.return %r2 : i64
    }
    llvm.func @fn_c(%x: i64) -> i64 {
      %a = llvm.call @fn_a(%x) : (i64) -> i64
      %b = llvm.call @fn_b(%a) : (i64) -> i64
      llvm.return %b : i64
    }
    llvm.func @fn_d(%x: i64) -> i64 {
      %c = llvm.call @fn_c(%x) : (i64) -> i64
      %r = llvm.mul %c, %x : i64
      llvm.return %r : i64
    }
  }
  """

  @llvm_ir_prog_a """
  define internal i64 @shared_helper(i64 %x) {
    %r = add i64 %x, 10
    ret i64 %r
  }
  define i64 @prog_a_entry(i64 %x) {
    %r = call i64 @shared_helper(i64 %x)
    ret i64 %r
  }
  define i64 @prog_a_aux(i64 %x) {
    %a = call i64 @shared_helper(i64 %x)
    %b = mul i64 %a, 3
    ret i64 %b
  }
  """

  @llvm_ir_prog_b """
  define internal i64 @shared_helper(i64 %x) {
    %r = add i64 %x, 20
    ret i64 %r
  }
  define i64 @prog_b_entry(i64 %x) {
    %r = call i64 @shared_helper(i64 %x)
    ret i64 %r
  }
  define i64 @prog_b_aux(i64 %x) {
    %a = call i64 @shared_helper(i64 %x)
    %b = mul i64 %a, 5
    ret i64 %b
  }
  """

  test "Beaver.Parallel.map preserves input order under LPT weight scheduling and short-circuits errors" do
    items = [1, 5, 2, 8, 3, 7, 4, 6]

    assert {:ok, squares} =
             Beaver.Parallel.map(items, fn x -> {:ok, x * x} end,
               max_concurrency: 3,
               weight: & &1
             )

    assert squares == Enum.map(items, &(&1 * &1))

    assert {:error, :boom} =
             Beaver.Parallel.map(items, fn x -> if x == 5, do: {:error, :boom}, else: {:ok, x} end, max_concurrency: 3)
  end

  test "Beaver.Parallel.map_chunks produces identical deterministic chunks regardless of thread count" do
    items = Enum.to_list(1..50)
    r1 = Beaver.Parallel.map_chunks(items, &Enum.sum/1, max_chunks: 7, max_concurrency: 1)
    r4 = Beaver.Parallel.map_chunks(items, &Enum.sum/1, max_chunks: 7, max_concurrency: 4)
    assert length(r1) == 7
    assert r1 == r4
    assert Enum.sum(r1) == Enum.sum(items)
  end

  test "MLIR.Context multithreading helpers toggle and inspect thread count" do
    Context.with_context([threading: true], fn ctx ->
      assert Context.multithreading_enabled?(ctx)
      assert Context.num_threads(ctx) >= 1
      assert ctx == Context.enable_multithreading(ctx, false)
      refute Context.multithreading_enabled?(ctx)
      assert ctx == Context.enable_multithreading(ctx, true)
      assert Context.multithreading_enabled?(ctx)
    end)
  end

  test "MLIR.Module.split partitions an LLVM-dialect module into balanced verified slices" do
    Context.with_context(fn ctx ->
      Module.with_module(ctx, @llvm_multi_fn_mlir, fn mod ->
        Module.with_split(mod, 3, [unique_suffix: ".__test_split"], fn slices ->
          assert length(slices) == 3

          for slice <- slices do
            assert MLIR.verify!(slice)
          end

          # Every public function must be defined in exactly one slice.
          defs =
            for slice <- slices,
                op <- Beaver.Walker.operations(Module.body(slice)),
                MLIR.Operation.name(op) == "llvm.func",
                Enum.any?(MLIR.Operation.blocks(op)),
                do: op["sym_name"] |> MLIR.Attribute.value()

          for name <- ~w(fn_a fn_b fn_c fn_d) do
            assert Enum.count(defs, &(&1 == name)) == 1
          end

          assert Enum.count(defs, &(&1 == "helper.__test_split")) == 1
        end)
      end)
    end)
  end

  test "LLVMIR.compile_module_parallel splits MLIR LLVM-dialect, compiles concurrently, and links cleanly" do
    dir = Path.join(System.tmp_dir!(), "beaver-par-mlir-#{System.unique_integer([:positive])}")

    try do
      Context.with_context(fn ctx ->
        Module.with_module(ctx, @llvm_multi_fn_mlir, fn mod ->
          assert {:ok, objects, metrics} =
                   LLVMIR.compile_module_parallel(mod,
                     partitions: 2,
                     max_threads: 2,
                     opt_level: 2,
                     unique_suffix: ".__par_mlir",
                     return_metrics: true
                   )

          assert length(objects) == 2
          assert Enum.all?(objects, &(is_binary(&1) and byte_size(&1) > 0))
          assert metrics.partitions == 2
          assert metrics.split_ns >= 0
          assert metrics.codegen_ns > 0

          lib =
            LLVMIR.link_shared!(
              Enum.map(objects, &%{object: &1}),
              Path.join(dir, "par_mlir" <> LLVMIR.shared_library_extension())
            )

          assert File.regular?(lib)
        end)
      end)
    after
      File.rm_rf(dir)
    end
  end

  test "LLVMIR.compile_objects splits LLVM IR and emits multiple linkable objects in parallel" do
    dir = Path.join(System.tmp_dir!(), "beaver-par-obj-#{System.unique_integer([:positive])}")

    try do
      assert {:ok, objects, metrics} =
               LLVMIR.compile_objects(@llvm_ir_prog_a,
                 partitions: 2,
                 max_threads: 2,
                 opt_level: 2,
                 slp_vectorization: false,
                 loop_vectorization: false,
                 return_metrics: true
               )

      assert objects != []
      assert Enum.all?(objects, &(is_binary(&1) and byte_size(&1) > 0))
      assert metrics.partitions == length(objects)

      lib =
        LLVMIR.link_shared!(
          Enum.map(objects, &%{object: &1}),
          Path.join(dir, "par_obj" <> LLVMIR.shared_library_extension())
        )

      assert File.regular?(lib)
    after
      File.rm_rf(dir)
    end
  end

  test "LLVMIR.link_and_compile_objects prevents internal symbol collisions across multiple split LTO programs" do
    dir = Path.join(System.tmp_dir!(), "beaver-par-lto-#{System.unique_integer([:positive])}")

    try do
      bc_a = LLVMIR.compile_object!(@llvm_ir_prog_a, format: :bitcode, opt_level: 0)
      bc_b = LLVMIR.compile_object!(@llvm_ir_prog_b, format: :bitcode, opt_level: 0)

      assert {:ok, objs_a, metrics_a} =
               LLVMIR.link_and_compile_objects([bc_a],
                 exports: ["prog_a_entry", "prog_a_aux"],
                 partitions: 2,
                 max_threads: 2,
                 opt_level: 2,
                 return_metrics: true
               )

      assert {:ok, objs_b, metrics_b} =
               LLVMIR.link_and_compile_objects([bc_b],
                 exports: ["prog_b_entry", "prog_b_aux"],
                 partitions: 2,
                 max_threads: 2,
                 opt_level: 2,
                 return_metrics: true
               )

      assert metrics_a.partitions >= 1
      assert metrics_b.partitions >= 1

      # Linking BOTH split LTO programs (which both defined `internal @shared_helper`) into one
      # shared library must succeed with zero duplicate-symbol errors.
      all_inputs = Enum.map(objs_a ++ objs_b, &%{object: &1})
      lib = LLVMIR.link_shared!(all_inputs, Path.join(dir, "multi_lto" <> LLVMIR.shared_library_extension()))
      assert File.regular?(lib)
    after
      File.rm_rf(dir)
    end
  end

  test "ArtifactCache.map_json! executes cache misses in parallel while preserving order" do
    dir = Path.join(System.tmp_dir!(), "beaver-cache-par-#{System.unique_integer([:positive])}")

    try do
      items = for i <- 1..6, do: %{"id" => i}

      {results, built} =
        ArtifactCache.map_json!(items, dir, "rev-1", fn _ -> false end, fn %{"id" => i} -> %{"sq" => i * i} end,
          max_concurrency: 3
        )

      assert built == 6
      assert results == for(i <- 1..6, do: %{"sq" => i * i})

      {cached, built2} =
        ArtifactCache.map_json!(items, dir, "rev-1", fn _ -> false end, fn _ -> raise "should hit cache" end,
          max_concurrency: 3
        )

      assert built2 == 0
      assert cached == results
    after
      File.rm_rf(dir)
    end
  end
end
