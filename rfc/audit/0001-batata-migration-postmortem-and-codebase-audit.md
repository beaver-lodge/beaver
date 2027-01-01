# Audit 0001: Batata 弃用 Beaver 复盘与 `beaver` 全仓架构审计

- **作者**：Beaver 维护团队
- **日期**：2027-01-01
- **状态**：Audited
- **审计基线**：`beaver@8bd3a606`（PR `#808`）· `batata@712bffa`
- **关联提案**：[RFC 0001（Beaver 2.0 分层解耦架构与彻底重构方案）](../0001-beaver-2-0-layered-architecture-and-refactor.md)

---

## 1. 审计目的

Batata 曾是 Beaver 最重度、最贴近生产级的外部编译器下游（通过 `compilers/sluice` 基于 Beaver 构建 Elixir/Erlang 的 MLIR/LLVM 后端）。然而在 2026 年 12 月下旬的短短两周内，Batata 分两步彻底移除了 Sluice 与 Beaver，改用零 BEAM 依赖的原生 MoonBit SSA→LLVM 编译器（`compilers/btt.mbt` / `btt-cc`）。

本审计基于 `beaver@8bd3a606` 与 `batata@712bffa` 的公开代码和 Git 提交记录，客观还原弃用过程、定位结构性病因，并对 Beaver 当前 **237 个核心源码文件 / 33,783 行代码** 做全量盘点，为 [RFC 0001](../0001-beaver-2-0-layered-architecture-and-refactor.md) 提供事实依据。

---

## 2. 演化时间线（两阶段弃用实证）

| 日期 | 仓库与提交 | 关键动作 | 暴露出的架构信号 |
| --- | --- | --- | --- |
| 2026-11-06 | `beaver@4d59550c`（`#784`） | 曾将核心压缩至 19,995 行，清理未用编排层 | 团队已意识到绑定层膨胀风险 |
| 2026-11-13 ~ 12-16 | `beaver@aad93688`（`#804`）、`ecfb5e56`（`#807`）、`8bd3a606`（`#808`） | 为支撑 Sluice 性能与稳定性，连续补入 `IRBatch`、`ir_fast.zig`（663 行）、`BeaverLLVMIR.cpp`（836 行）、`BeaverAnalysis.cpp`（1,141 行）、`Safepoint`（606 行）、`StructLayout`、`Parallel` | **源码总规模反弹至 33,783 行（+69%）**；为了绕开 NIF 边界和 Elixir 性能瓶颈，大量逻辑被迫不断下沉为定制 C++/Zig 补丁 |
| 2026-12-16 | `batata@16eec6b` | Sluice 将恢复展开与 SSA 支配修复委托给 `Beaver.MLIR.Safepoint` | Beaver/Sluice 紧耦合达到顶峰 |
| 2026-12-18 | `batata@53d41b0` | Sluice 在 `:dev` 路径新增 `Sluice.Guest.DevLLVM`（734 行直接发射文本 `.ll`）和 `FastBuilder`（绕开 `IRBatch.Builder`） | **第一阶段弃用**：仅隔 48 小时，下游主动跳过 MLIR 构图、5 个 Dialect Conversion Pass 与 `translateModuleToLLVMIR`，MLIR 价值在该路径归零 |
| 2026-12-28 | `batata@20a4bfc` → `3cfc62e` | 新增 MoonBit `btt-cc`（9,182 行起步）与零依赖 `batata/typed_macro`，同日删除 **38,137 行** `compilers/sluice` | **第二阶段弃用**：彻底斩断对 BEAM、Sluice、Beaver 与 MLIR 的全部依赖，改用 813 行纯 C `dlopen(libLLVM 18..24)` 发射 `.o` |

---

## 3. 导致下游放弃的 6 条结构性病因

### 病因 1：宿主强绑定悖论（Zero-BEAM 目标 vs BEAM NIF 强制宿主）
- Beaver 的全部运行入口绑定在 BEAM NIF 上，运行时同时依赖 `libBeaverNIF.{so,dll}` + `libbeaver_core` + `libbeaver_callback_bridge` + `libMLIRBeaver` 多个动态库分区。
- Batata 为在无 BEAM 环境下加载 Beaver，不得不在 `crates/btt-nif/src/lib.rs` 中自行实现 **978 行 OTP 28 `erl_nif` 2.17 ABI 仿真层**（含跨线程邮箱桥和资源引用计数），并依赖常驻 daemon 进程摊薄启动延迟。
- 一旦下游要求独立单文件分发或非 BEAM 宿主（CLI / Rust / 浏览器 WASM），强绑定 BEAM 的工具包就会从助力变成最大架构阻力。

### 病因 2：强制绑定重型 MLIR，通用后端被迫支付全额“多层抽象税”
- 对 Batata 这类前端已产出 Checked SSA IR 的通用语言编译器，从 SSA 到机器码的最短路径是 `SSA → 文本 LLVM IR → libLLVM 并行发射 .o`。
- 走 Beaver 的完整路径则必须经过：
  1. Elixir 端拼装不可变 `IRBatch`/结构体 Spec（Sluice 甚至被迫重写 `FastBuilder` 避开 `apply/3`、逐常量 `Map.merge` 与双遍序列化）；
  2. 跨 NIF 做 Term 编解码与 `Beaver.Execution` 线程池派发；
  3. C++ 构造 MLIR `Operation` 对象图、运行 Verifier 与多趟 Dialect Conversion Pass（`symbol-dce`、`convert-arith/cf/func-to-llvm`、`reconcile-unrealized-casts`）再转译 LLVM IR；
  4. 最终进入 LLVM `PassBuilder` 与目标码生成。
- 实证表明，去掉第 3 步后冷编译速度立刻大幅改善，且 Beaver 不得不在 [`AGENTS.md`](../../AGENTS.md#L32-L50) 中强制要求 cgroup v2 限额（`MemoryMax=10G`、`BEAVER_MAX_CONCURRENCY=2`）以防重型编译压垮宿主机。

### 病因 3：五套工具链混编与单一 LLVM 版本硬锁死，分发成本极高
- 检查 [`build.zig`](../../build.zig)、[`native/CMakeLists.txt`](../../native/CMakeLists.txt)、[`mix.exs`](../../mix.exs) 与 [`native-deps.json`](../../native-deps.json)，构建 Beaver 需同时协调：
  1. `Mix` + `elixir_make`；
  2. `CMake` + C++17（编译 `native/lib/CAPI/*.cpp`）；
  3. `Zig`（`build.zig` + `addTranslateC`）；
  4. `Kinda` 绑定框架；
  5. **环形代码生成链路**：`build.zig` 调 `elixir` 跑 `gen_header.exs` → 调 `zig cc -Xclang -ast-dump=json` 导出 AST JSON → 再调 `elixir` 跑 `gen_manifest.exs` 生成 `capi_manifest.json` / `capi_callback_bridge.json` → 再喂给 `addTranslateC` 和 Elixir 编译期宏展开。
- 同时 [`native-deps.json`](../../native-deps.json) 精确钉死了单一 `llvm/eudsl` 提交（`378916e7f7c7...`），[`BeaverLLVMIR.cpp`](../../native/lib/CAPI/BeaverLLVMIR.cpp#L55-L58) 无条件初始化 `NVPTX` 目标。
- 对比 Batata 的 `compilers/btt.mbt/native_llvm/llvm_bridge.c`：813 行纯 C，零编译期 LLVM 头文件依赖，零 rpath 耦合，运行期 `dlopen` 兼容宿主机 **LLVM 18–24** 任意版本。

### 病因 4：跨边界双内存模型（BEAM 不可变堆 + 手动 C++ 析构顺序）
- 在 Elixir 不可变数据结构上做高频图遍历、支配树、寄存器分配会产生大量短命堆分配；
- 同时 [`guides/architecture.md`](../../guides/architecture.md#L33-L42) 明确要求调用方手工维护 MLIR 原生对象生命周期（必须先销毁 `Module` 再销毁 `Context`，不可复用已销毁句柄），且跨越 NIF 资源表维护双重引用计数。结果是**同时承受了动态语言的图遍历开销与 C++ 的手动内存管理风险**。

### 病因 5：C++ ↔ BEAM 双向重入回调复杂度高且无崩溃隔离
- [`native/src/callback_bridge.zig`](../../native/src/callback_bridge.zig)（334 行）与 [`lib/beaver/execution.ex`](../../lib/beaver/execution.ex) 通过 `enif_alloc_env` → `beam.send_advanced` → BEAM 进程 `receive` 实现 C++ Pass/Transform/MemoryEffects/Trait 反向调用 Elixir。
- [`execution.ex`](../../lib/beaver/execution.ex#L45-L53) 注释直言：*“timing out does not cancel native work”*。在宿主机进程内执行 MLIR/LLVM 意味着任何断言失败、析构错序或内存耗尽都会直接击穿整个 BEAM VM（产生 `erl_crash.dump`）。

### 病因 6：2,154 项细粒度 C API 透传掩盖了编译器作者真正的高价值原语
- Beaver 投入了极大复杂度去 1:1 反射庞大的 MLIR C API（`capi_manifest.json` 实测生成 **2,154 条** `nif_decls`），但下游真正反复依赖并最终在 `batata/typed_macro` 中独立抽离的能力其实是：
  1. **Single Source of Truth 的 ABI/StructLayout/BitPack 规范**（带确定性哈希指纹，多目标同步生成 Host/Device 绑定）；
  2. **零外部依赖的内存 SSA / CFG / Dataflow / Safepoint / E-Graph 图分析原语**；
  3. **按需选择后端**（CPU 场景直出 LLVM IR；GPU/张量场景才进入 MLIR/Triton）。

---

## 4. `beaver@8bd3a606` 全仓代码规模与模块去留盘点

### 4.1 代码体量分布

| 区域 | 文件数 | 代码行数 | 占比 | 说明 |
| --- | ---: | ---: | ---: | --- |
| `lib/**/*.ex(s)` | 169 | 23,149 | 68.6% | Elixir DSL、C API 封装、Dialect/Pass/Conversion/Slang/Build/IRBatch |
| `native/src/*.zig` | 38 | 5,486 | 16.2% | Kinda NIF 桥、`ir_fast`、`conversion`、`ir_batch`、`callback_bridge` |
| `native/lib/CAPI/*.cpp` | 11 | 3,932 | 11.6% | `BeaverAnalysis`（1,141）、`BeaverLLVMIR`（836）、`BeaverExecution`（785）等 |
| `native/tools/*` | 5 | 672 | 2.0% | `gen_header.exs`、`gen_manifest.exs`、`ods-extract`（含 `CMakeLists.txt`） |
| `native/include/**/*.h` | 14 | 544 | 1.6% | 自定义 Beaver MLIR C 扩展头 |
| **合计** | **237** | **33,783** | **100%** | 相比 `#784` 瘦身后的 19,995 行已回涨 +69% |

### 4.2 逐子系统审计与去留判定

| 现状子系统（路径） | 规模 | 审计结论 | Beaver 2.0 处置建议 |
| --- | ---: | --- | --- |
| `lib/beaver.ex`、`env.ex`、`ssa.ex`、`sigils.ex`、`deferred.ex` | ~693 行 | **核心差异化资产** | **保留并提纯**：作为 L3 Elixir 旗舰 DSL 前端，改接 L1 粗粒度 Binary IR，去除裸 MLIR 指针耦合 |
| `lib/beaver/ssa/*`、`mlir/cfg.ex`、`mlir/safepoint.ex`（606 行）、`mlir/struct_layout.ex`、`mlir/dominance_info.ex`、`mlir/template/*`、`native/lib/CAPI/BeaverAnalysis.cpp` | ~4,077 行 | **被误埋在 MLIR/BEAM 下的真正高价值核心** | **下沉重写进 MoonBit L1 `beaver-core`**：脱离 `MlirContext` 独立存在，补齐多目标 BitPack ABI 指纹与通用 Dataflow，同时编译到原生与 WASM |
| `lib/beaver/mlir/target/llvmir.ex`、`native/lib/CAPI/BeaverLLVMIR.cpp`、`native/src/llvm_ir.zig` | ~2,001 行 | **混合了 MLIR 转译与 LLVM 发射，且硬锁 LLVM 版本** | **拆出 L2a `beaver-llvm-lite`**：以 `dlopen(libLLVM 18..24)` 替代编译期链接，支持直出文本 `.ll` 并行发射 `.o`；MLIR→LLVM 转译留在 L2b |
| `lib/beaver/mlir/triton*`、`mlir/cuda.ex`、`mlir/transform*`、`mlir/dialect/*`、`native/src/cuda_runner.zig`、`BeaverGPU.cpp`、`guides/transform-autotuning.md` | ~3,019 行 | **MLIR 真正不可替代的主战场** | **收敛为 L2b `beaver-mlir` / `beaver-gpu` 可选后端包**：聚焦 GPU/Triton/Transform 自动调优，采用粗粒度管线接口，不再捆绑进默认核心 |
| `lib/beaver/build/*`、`parallel.ex`、`mlir/action_tracing.ex`、`mlir/optimization_remarks.ex`、`mlir/diagnostic.ex` | ~1,593 行 | **高价值工程基座，但当前强耦合进程内 NIF** | **保留理念并升级**：ArtifactCache + 并行调度升级为支持 in-proc / out-of-proc Worker 的统一执行器，并输出结构化 JSON 诊断与耗时归因 |
| `lib/beaver/mlir/capi*.ex`、`native/tools/capi/*`、`native/src/capi_registry.zig`、`native/src/mlir_capi.zig`、`native/src/ir_fast.zig`、`lib/beaver/mlir/ir_batch*` | ~3,192 行 | **细粒度 C API 透传与为修补 NIF 边界产生的次生复杂度** | **冻结并逐步移除**：不再维护 2,154 项细粒度反射包装与 `clang -ast-dump` 环形构建，由 `<= 40` 个粗粒度 C ABI + Binary IR 取代 |
| `lib/beaver/mlir/callback_server.ex`、`external_interface.ex`、`external_pass.ex`、`memory_effects.ex`、`conditionally_speculatable.ex`、`trait.ex`、`native/src/callback_bridge.zig`、`callback_args.zig`、`execution.ex`、`BeaverExecution.cpp` | ~2,181 行 | **最高复杂度与最高崩溃风险区** | **彻底废弃 C++→BEAM 重入回调**：改为声明式规则/PDL、原生/WASM Pass 插件或纯数据快照变换 |
| `lib/beaver/slang.ex`、`lib/beaver/pattern*`、`lib/beaver/mlir/conversion*`、`native/src/conversion.zig` | ~4,336 行 | **重度依赖动态方言与细粒度 C++ 回调** | **按需精简迁移至 L2b**：仅保留声明式方言 Schema 与 PDL/声明式 Conversion Plan，移除运行期重入 Elixir 回调路径 |
| `lib/beaver/enif*`、`native/src/enif_support.zig`、`windows_enif.zig`、`Kinda` 依赖 | ~518 行 + 外部绑定框架 | **强绑定 BEAM NIF 细节与多构建栈粘合剂** | **大幅削减**：原生核心不依赖 `erl_nif`，Elixir 绑定层仅通过极薄的粗粒度 NIF/Port 接入，不再依赖 `Kinda` 做全量类型反射 |
| `lib/beaver/wasm*` | ~174 行 | **方向正确但未发挥原生编译优势** | **升级为 L1 原生导出目标**：直接将 `beaver-core` 编译为 `wasm`/`wasm-gc` 供浏览器 IR Studio 与沙箱 Verifier 使用 |

---

## 5. 审计结论

1. **问题不在开发者的执行力，而在初始抽象边界划错了地方**：`#804`、`#807`、`#808` 已经在现有架构内把 NIF 优化做到了极致，但越优化代码越膨胀，依然无法抹平 BEAM 宿主锁定、MLIR 多层税和 5 套工具链耦合。
2. **Beaver 不应再试图服务“通用 CPU 语言的零依赖编译器后端”**，而应彻底剥离 MLIR 硬依赖、把真正通用的编译器基础设施下沉为轻量原生核心，并把 Elixir/BEAM 的并发容错优势重新聚焦到 **GPU/异构内核编译、分布式自动调优（Autotuning）与 AI-Native 确定性编译反馈**。
