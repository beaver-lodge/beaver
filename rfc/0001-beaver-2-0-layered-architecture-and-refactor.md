# RFC 0001: Beaver 2.0 分层解耦架构与彻底重构方案

- **作者**：Beaver 维护团队
- **日期**：2027-01-01
- **状态**：In Review
- **相关仓库**：`beaver`（基线 `8bd3a606`）
- **相关文档**：[Audit 0001（Batata 弃用 Beaver 复盘与全仓架构审计）](audit/0001-batata-migration-postmortem-and-codebase-audit.md)、[`guides/architecture.md`](../guides/architecture.md)
- **相关 PR / Issue**：[#809](https://github.com/beaver-lodge/beaver/pull/809)（后续按 Stacked PR 依次推进 Phase 1 / Phase 2 / Phase 3）

---

## 1. 背景与问题

[Audit 0001](audit/0001-batata-migration-postmortem-and-codebase-audit.md) 完整复盘了 Batata 从重度依赖 Beaver 到最终分两步彻底移除 Sluice/Beaver 的过程，并核实了 `beaver@8bd3a606` 的现状（237 个核心源码文件、33,783 行代码）。核心矛盾集中在 4 点：

1. **宿主与后端双重锁死**：Beaver 将 Elixir/BEAM NIF、MLIR C++ 运行时与单一预编译 `llvm/eudsl` 提交（`native-deps.json`）捆绑为单一强耦合单体。不想引入 BEAM 或不想引入 300MB+ 锁版本 MLIR 的下游根本无法按需复用。
2. **细粒度跨边界 FFI 带来不可逆的复杂度膨胀**：为把 2,154 个 MLIR C API 与 C++ 回调暴露给 Elixir，项目叠加了 **5 套构建/代码生成链路**（Mix + `elixir_make` + CMake + Zig `addTranslateC` + `clang -ast-dump=json`/Elixir 双向脚本 + Kinda）以及 `ir_fast.zig`、`IRBatch`、`callback_bridge.zig` 等大量修补代码，仍无法避免手动析构顺序与进程内崩溃风险（`erl_crash.dump`）。
3. **高价值原语被埋在重壳之下**：编译器真正高频复用的能力——内存 SSA/CFG 图、Dataflow、Safepoint 协程降级、多目标 ABI/BitPack 单一事实源（带确定性哈希指纹）——本来**完全不需要 `MlirContext`**，目前却强依赖 MLIR C++ 才能使用。
4. **没有发挥 BEAM 真正的比较优势**：拿 BEAM 去做数万条底层 IR 节点遍历是扬短避长；BEAM/OTP 真正无敌的战场是**分布式自动调优调度、超时/OOM 故障隔离、交互式 Livebook 探索与 AI Agent 闭环编排**。

与其继续在现有 3.3 万行 C-API 胶水层上修修补补，本 RFC 提议实施 **Beaver 2.0 架构级重构**。

---

## 2. 目标与非目标

- **目标**：
  - **彻底分层解耦**：拆分出零 LLVM/MLIR 依赖、零 BEAM 依赖的原生核心层 `beaver-core`（L1），让 CPU 轻后端 `beaver-llvm-lite`（L2a）与 GPU/Tensor/MLIR 后端 `beaver-mlir`（L2b）按需插拔。
  - **消灭跨版本 LLVM 分发噩梦**：L2a 采用纯 `dlopen(libLLVM 18..24)`，零编译期 LLVM 头文件与 rpath 耦合，支持直接从 L1 文本 `.ll` 原生线程池并发发射 `.o` / JIT。
  - **用粗粒度协议取代细粒度 NIF 与双向回调**：以紧凑 Binary IR 批量往返、声明式 Pipeline/Rewrite 规范和 `<= 40` 个稳定 C ABI 入口，彻底取代 2,154 项 C API 反射与 `callback_bridge`。
  - **收敛构建体系与消除内存/崩溃隐患**：将 5 套混合构建链收敛为单一原生构建；L1 采用 Arena/索引句柄（无裸指针悬空、无手动 `destroy` 顺序要求）；L2 后端原生支持同协议 Out-of-proc Worker 进程隔离。
  - **重新锚定 Elixir 旗舰价值**：Elixir 层瘦身至 `< 5,000` 行，专注优雅的宏 DSL、多目标 Kernel ABI 契约、Livebook 工作台，以及基于 OTP 的分布式 GPU/Triton/Transform 自动调优与 AI-Native 结构化编译反馈。

- **非目标（明确不做）**：
  - **不再试图 1:1 暴露全部上游 MLIR C API**：需要逐行调 C++ MLIR 内部接口的研究场景应直接使用上游 C++/Python 绑定，不再由 Beaver 承担 2,154 项符号的跨语言维护成本。
  - **不再支持 C++ Pass 同步重入回调 Elixir 进程**：彻底废弃 `Beaver.MLIR.CallbackServer` / `callback_bridge.zig` 模式。
  - **不强求为通用 CPU 编程语言做“全量 MLIR 后端”**：CPU 通用编译默认走 `beaver-core → beaver-llvm-lite`，MLIR 明确聚焦于多维张量、GPU（CUDA/Triton）、Transform Schedule 自动调优与硬件综合等领域。
  - **不以大爆炸重写阻断主干**：所有改造分 3 个独立可验收阶段推进，每阶段都有清晰回退边界。

---

## 3. 方案设计

### 3.1 Beaver 2.0 分层架构总览

```mermaid
flowchart TB
  subgraph L3["L3 · 多语言轻量前端与编排层（无裸 C++ 指针）"]
    EX["Elixir 旗舰层 (< 5k LOC)<br/>mlir 宏 DSL · Livebook · OTP 分布式 Autotuning 调度"]
    CLI["独立 CLI / WASM IR Studio<br/>（零 BEAM 依赖，浏览器可视化 CFG/Dataflow/IR）"]
    ABI_GEN["多目标 Kernel ABI 生成器<br/>Elixir / Python / JS-WASM / C11 / MSL / Triton 签名 + FNV-1a 指纹"]
  end

  subgraph PROTO["粗粒度跨边界契约（Binary IR · 声明式 Pipeline Spec · JSON 诊断）"]
    WIRE["< 40 个稳定 C ABI 入口 / 同协议 Out-of-proc Worker（stdin/stdout 或 UDS）"]
  end

  subgraph L1["L1 · beaver-core（MoonBit 原生单一语言 · 零 LLVM/MLIR/BEAM 依赖）"]
    IR["Arena 索引化 SSA/Region IR（u32 句柄，零悬空指针）"]
    ANA["通用分析与变换：CFG/Dominance · Dataflow · Safepoint · StructLayout/BitPack · 可选 E-Graph"]
    SER["互操作编解码：Binary IR ↔ MLIR Text ↔ LLVM .ll"]
  end

  subgraph L2["L2 · 可插拔原生后端（按需加载，互不污染）"]
    LLVM_LITE["L2a · beaver-llvm-lite（默认 CPU 后端）<br/>纯 dlopen(libLLVM 18..24) · 零头文件 · 多线程并发 .o / JIT"]
    MLIR_GPU["L2b · beaver-mlir / beaver-gpu（可选独立包）<br/>Triton · CUDA · Linalg/TOSA · Transform Schedule · PDL"]
  end

  EX --> WIRE
  CLI --> WIRE
  ABI_GEN --> L1
  WIRE --> L1
  L1 -->|"直出 .ll / 轻量 LLVM-C"| LLVM_LITE
  L1 -->|"按需 MLIR Text/Bytecode"| MLIR_GPU
```

### 3.2 四项核心设计决策

#### 决策 A：`beaver-core`（L1）——基于 MoonBit 的零外部依赖 Arena 化原生中台
- **实现语言选型（已定案：MoonBit）**：统一采用 **MoonBit**（`moon` / `moonc`）实现 `core/`（`beaver-core`）。MoonBit 单一工具链同时产出零 LLVM/零 BEAM 依赖的 `native` 产物（独立 CLI / 常驻 Worker / 通过 `native-stub` 暴露 `<= 40` 个稳定 C ABI）以及 `wasm` / `wasm-gc` 产物（供浏览器 IR Studio 与沙箱 Verifier 使用），具备代数数据类型、模式匹配、极快增量编译速度与无手动 `free` 崩溃风险，且与下游 `batata/compilers/btt.mbt` 技术栈直接对齐。
- **句柄与内存模型**：
  - 废除把 `MlirContext` / `MlirModule` / `MlirOperation` 裸指针跨语言传递的做法；
  - IR 内部使用基于 Arena 的强类型整数索引（`FuncId(u32)`、`BlockId(u32)`、`OpId(u32)`、`ValId(u32)`），整个 `Module` 一次分配、一次释放，彻底消灭 *“先删 Module 再删 Context”* 的生命周期陷阱。
- **内置高价值原语（吸收 `beaver` 历史积累与 `batata/typed_macro` 经验）**：
  1. **`abi` 模块**：声明式 `StructLayout` / `BitPackSpec` / `KernelAbiSpec` 作为 Single Source of Truth，产出确定性 64-bit FNV-1a ABI 指纹，并同步生成 LLVM IR、C11、Elixir、JS/WASM、Metal/CUDA 侧的打包/解包与签名校验代码；
  2. **`ssa` + `dataflow` + `safepoint` 模块**：脱离 MLIR 独立运行的通用 CFG/支配树、前向抽象解释与后向活跃度分析、协程/抢占安全点拆解（替代现存 1,141 行 `BeaverAnalysis.cpp` + 606 行 `safepoint.ex` 的跨语言耦合实现）；
  3. **`diagnostics` 模块**：所有校验错误、Pass 耗时、代码体积归因统一输出结构化 JSON，天然可供人类、CI 与 AI Coding Agent 消费。

#### 决策 B：粗粒度跨边界协议（消灭逐 Op NIF 与 `callback_bridge`）
- 宿主机与引擎之间只允许 **4 类粗粒度调用**（均采用紧凑版本号前缀的 Binary IR 协议，如 `BVIR1`）：

```text
1. bvr_verify_and_analyze(binary_ir, analyses_mask) -> (diagnostics_json, analysis_summary_json)
2. bvr_transform(binary_ir, pipeline_spec_json)     -> (binary_ir_out, pass_trace_json, diagnostics_json)
3. bvr_emit_object(binary_ir, target_spec_json)     -> (object_bytes | llvm_ir_text, stats_json, diagnostics_json)
4. bvr_run_gpu_schedule(mlir_or_bvir, schedule_spec)-> (ptx_or_cubin, profile_json, diagnostics_json)
```

- **自定义变换怎么写？**
  - **声明式优先**：常见代数化简、Dialect Lowering 通过声明式规则表 / PDL 提交到原生层执行；
  - **纯数据 Pass**：宿主侧若需用 Elixir 写高层变换，直接对 `beaver-core` 导出的不可变结构/Binary IR 做纯函数变换，再整包回传验证；
  - **高性能自定义 Pass**：以原生库或 WASM 插件形式注册到 `beaver-core`，绝不在 C++ Pass 内部反向阻塞等待 BEAM 邮箱。
- **双模式执行（In-proc / Out-of-proc 同协议）**：
  - L1 纯内存分析与轻变换可直接走薄 NIF（微秒级延迟、内存安全）；
  - L2a/L2b 的 LLVM/MLIR/CUDA 后端支持一键切换为 **无状态常驻子进程 Worker**（通过 Unix Domain Socket / Pipe 复用同一套 `BVIR1` 协议），由 OTP `Supervisor` 管理超时强杀、内存上限与崩溃自动拉起，彻底隔离 C++ assertion 崩溃。

#### 决策 C：`beaver-llvm-lite`（L2a）——零头文件 `dlopen(libLLVM 18..24)`
- 直接复刻经 Batata 生产验证的便携式动态加载模式：
  - 仅需 ~800–1,000 行纯 C/原生桥接代码，不依赖编译期 LLVM 头文件，不硬编码 `rpath`；
  - 运行期按 `BEAVER_LLVM_LIB` → `LLVM_PREFIX` → 系统标准路径依次 `dlopen` `libLLVM`（兼容 LLVM 18–24），动态绑定约 30 个稳定 LLVM-C 符号（`LLVMParseIRInContext2`、`LLVMRunPasses`、`LLVMTargetMachineEmitToFile` 等）；**若显式传入 `BEAVER_LLVM_LIB` 但路径不存在或库损坏，必须立即返回结构化诊断错误而非静默回退到系统默认库**；
  - 支持多模块 LPT 负载均衡分片与原生线程池并行发射 PIC `.o`，且不强制链接 `NVPTX`。
- 由此实现：**`mix deps.get && mix test` 在零 LLVM 环境下也能全绿通过 L1**；安装任意系统 LLVM（如 `brew install llvm` 或 `apt install libllvm-20`）即可直接启用 L2a，无需下载 300MB 锁提交预编译包。

#### 决策 D：聚焦高价值主战场——GPU / Triton / OTP 分布式自动调优
- 将 `lib/beaver/mlir/triton*`、`cuda.ex`、`transform*` 与 `native/lib/CAPI/BeaverGPU.cpp` / `cuda_runner.zig` 独立拆包为可选依赖 **`beaver_mlir`**（仅在用户声明 `{:beaver_mlir, ...}` 时拉取 MLIR/Triton 预编译产物）。
- 在 Elixir 层把真正发挥 BEAM 强项的场景打造成一等公民：
  - **OTP 分布式 Autotuner**：利用 `Task.Supervisor` / 分布式节点并行编译和实测几十组 MLIR Transform Schedule 或 Triton tile 配置，自动做超时熔断、结果缓存（`ArtifactCache`）与确定性评测报告输出；
  - **多目标 Kernel ABI + Livebook / Browser WASM Studio**：一份内核定义同时生成 Elixir 调用桩与 GPU/LLVM 签名，并在 Livebook 或浏览器中实时检视 CFG、Dataflow、IR 变换轨迹与实测性能。

### 3.3 现有模块迁移与裁撤对照

| 动作 | 涉及路径（相对仓库根） | 说明 |
| --- | --- | --- |
| **新建（L1）** | `core/`（MoonBit `beaver-core` 原生工作区） | Arena IR、`abi`、`ssa`、`dataflow`、`safepoint`、`bvir`、`wasm_api` |
| **新建（L2a）** | `backends/llvm-lite/` | 便携 `dlopen(libLLVM 18..24)` 桥接与并行 `.o` 发射器 |
| **拆分独立包（L2b）** | `backends/mlir/`（迁移自 `triton*`、`cuda*`、`transform*`、`dialect/*`、`BeaverGPU.cpp`） | 独立发布为可选包 `beaver_mlir`，粗粒度接口，支持 Worker 隔离 |
| **大幅瘦身保留（L3）** | `lib/beaver.ex`、`env.ex`、`ssa.ex`、`sigils.ex`、`build/*`、`parallel.ex` | 目标 `< 5,000` 行，去除裸指针封装，增加 OTP Autotuner 与 Worker 管理 |
| **Phase 1 冻结、Phase 2–3 删除** | `lib/beaver/mlir/capi*.ex`、`native/tools/capi/*`、`native/src/ir_fast.zig`、`native/src/callback_bridge*.zig`、`lib/beaver/mlir/callback_server.ex`、`external_interface.ex`、`external_pass.ex`、`Kinda` 依赖、`native/CMakeLists.txt`（从默认核心移除） | 预计净削减 **> 18,000 行** 胶水与构建代码 |

### 3.4 三阶段渐进实施路线图（Stacked PR 推进）

| 阶段 | 核心交付物 | 风险控制与兼容策略 |
| --- | --- | --- |
| **Phase 1 · 止血与解耦** | 1. 落地 `backends/llvm-lite/`（零头文件 C `dlopen(libLLVM 18..24)` + 文本 `.ll` 并行 `.o` 发射器 + `Beaver.LLVM.Lite` Elixir 封装）；<br>2. 在现有仓库冻结 `capi*`（2,154 项 `nif_decls` 上限）与 `callback_bridge`（通过自动化 CI 冻结护栏测试与文档/元数据标记，不破坏 `--warnings-as-errors`，不再接受新细粒度包装）；<br>3. 为 `Beaver.Build` / 编译执行增加 Out-of-proc Worker 隔离模式（进程级崩溃隔离 + 真实 `SIGKILL` 超时回收）。 | 既有 `0.4.x` API 保持可用且 CI `--warnings-as-errors` 全绿；新老 LLVM 发射路径通过配置开关并存对照，出现回退一键切回。 |
| **Phase 2 · MoonBit 核心下沉与构建收敛** | 1. 落地零依赖 MoonBit 原生 `core/`（`beaver-core`：Arena IR + `abi` FNV-1a 指纹 + `ssa`/`dataflow`/`safepoint` + `BVIR1` 编解码 + `<= 40` 稳定 C ABI + `wasm`/`wasm-gc` 目标）；<br>2. Elixir 宏 DSL（`mlir do ... >>> ...`）与 `Beaver.Core` 接入 `BVIR1` 批量提交与 MoonBit Worker/C ABI；<br>3. 脱离默认核心对 `Kinda`、`CMake`、`clang -ast-dump` 环形脚本与预编译 `llvm/eudsl` 的强制依赖（保留可选兼容开关）。 | 用现有 `test/sluice_driven_refactoring_test.exs`、`ssa_schema_test.exs`、`cfg_and_pass_infra_test.exs` 作为语义等价回归基准；干净无 LLVM 环境跑全量 MoonBit L1 测试 < 15 秒。 |
| **Phase 3 · 生态收口与 2.0 发布** | 1. 将 MLIR/Triton/CUDA/Transform 迁入独立可选包 `beaver_mlir`（走同一 `BVIR1` + Worker 契约）；<br>2. 删除已废弃的细粒度 `capi*` 与 `callback_bridge`；<br>3. 交付 OTP 分布式 Autotuning 指南、多目标 Kernel ABI 示例与浏览器 WASM IR Studio，发布 `Beaver 2.0`。 | 旧版 `0.4.x` 保持维护分支供存量细粒度 C-API 用户停泊，升级文档提供逐模块迁移对照表。 |

---

## 4. 复杂度、安全与兼容性评估

- **代码与构建复杂度**：
  - 核心构建链路从 **5 套（Mix + `elixir_make` + CMake + Zig `translate-c`/AST-dump + Kinda）收敛为 1 套 MoonBit 原生构建 + 薄 Mix 集成**；
  - 默认核心（L1 + L2a + L3）代码量目标从当前的 **33,783 行** 压降至 **12,000 行以内**（其中 Elixir 侧 `< 5,000` 行），删除约 18,000+ 行 C-API 反射与 NIF 边界补丁代码。
- **内存安全与崩溃隔离**：
  - L1 彻底消除裸指针跨语言传递与析构顺序依赖，杜绝 UAF / 双重释放；
  - L2a/L2b 的 Out-of-proc Worker 模式使 LLVM/MLIR/CUDA 的断言失败、段错误或 OOM 严格局限在子进程内，由 OTP `Supervisor` 捕获并转为结构化 `{:error, %Diagnostic{}}`，不再触发宿主机 `erl_crash.dump`；
  - 超时取消变为真实的进程 `SIGKILL` 回收，修复现存 [`execution.ex`](../lib/beaver/execution.ex#L45-L53) 超时后原生线程无法取消的泄漏问题。
- **兼容性与回滚**：
  - `0.4.x` 分支保留为 LTS 兼容支线；
  - Phase 1/2 期间新老路径可按模块或后端开关并行验证，任一阶段未达验收指标可独立回退而不破坏主干发布；
  - 保留用户最认可的 Elixir 表面语法（`mlir do ... >>> ...` 与 `~t{}` / `~a{}` 习惯用法），仅移除依赖裸 `MlirContext` 指针手工管理与 `callback_bridge` 的旧接口。

---

## 5. 验收标准

| 维度 | 量化验收条件 | 必测反例 |
| --- | --- | --- |
| **零 LLVM 独立构建（L1）** | 在未安装 LLVM/MLIR、未装 CMake、未装 Kinda 的干净环境中，完成 `beaver-core` 构建与全量单元测试耗时 **< 15 秒**；同时产出可用的 `wasm`/`wasm-gc` 制品。 | 环境中完全移除 `llvm-config`、`libLLVM` 与 `cmake`，L1 构建和测试必须依然全绿。 |
| **跨版本动态 LLVM 兼容（L2a）** | `beaver-llvm-lite` 单一编译产物无需重编，在 Linux x64 与 macOS arm64 上通过 `dlopen` 实测兼容至少 **3 个不同主版本系统 `libLLVM`**（覆盖 LLVM 18–24 区间），并行发射 PIC `.o` 并成功链接执行。 | 传入不存在或损坏的 `BEAVER_LLVM_LIB` 时，返回结构化诊断错误而非崩溃或静默跳过。 |
| **冷编译性能与内存** | 相比 `beaver@8bd3a606` 的 MLIR 全路径，同规模 100 函数 SSA 模块经 `beaver-core → beaver-llvm-lite` 冷编译至 `.o` 耗时降低 **≥ 3×**，峰值 RSS 降低 **≥ 50%**。 | 在受限内存环境（如 2 GB cgroup）下并发编译，不发生 OOM 拖死宿主机。 |
| **崩溃与超时隔离** | 在 Out-of-proc Worker 模式下故意触发原生后端 `abort()` / 非法 IR 断言 / 死循环超时，宿主机 BEAM 进程 **0 崩溃、0 残留僵尸线程**，在约定超时后 200 ms 内返回结构化错误并自动恢复下一个任务。 | 连续注入 10 次崩溃/超时任务后，第 11 次正常任务必须成功返回且内存无泄漏。 |
| **代码规模与接口收敛** | Phase 3 完成时：默认核心不再依赖 `Kinda` 与 `clang -ast-dump`；跨边界 C ABI 入口数 **≤ 40**；Elixir 核心层 `< 5,000` 行；`beaver_mlir` 可作为独立包按需安装并完整通过 Triton/Transform 回归集。 | 仓库默认构建中检出对 `callback_bridge` 或全量 `capi_manifest.json` 的硬依赖即判定未通过。 |
