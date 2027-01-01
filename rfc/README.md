# Beaver RFC

Beaver 的架构设计提案（RFC）与系统性审计复盘目录，参考 [`moonbitlang/moonhub-rfc`](https://github.com/moonbitlang/moonhub-rfc) 的组织方式与评审流程。

- **已上线功能的使用文档**：请见 [`guides/`](../guides/)。
- **本目录职责**：存放尚未定稿或跨模块的架构重构提案、模块去留审计与阶段路线图。

## RFC 列表

编号采用 4 位补零前缀（`0001-xxx.md`），直接置于 `rfc/` 目录，状态分为 `Draft` / `In Review` / `Accepted` / `Implemented` / `Superseded`。

| 编号 | 标题 | 状态 | 备注 |
| --- | --- | --- | --- |
| `0000` | [RFC 模板](0000-template.md) | Template | 新增提案请从此模板复制 |
| `0001` | [Beaver 2.0：分层解耦架构与彻底重构方案](0001-beaver-2-0-layered-architecture-and-refactor.md) | In Review | 核心以 **MoonBit** 下沉为零 LLVM 依赖原生层 `beaver-core`、`dlopen(libLLVM 18..24)` 轻后端、MLIR/GPU 按需插件化、冻结并废弃 2,154 项细粒度 C API 与 `callback_bridge`、构建链收敛与三阶段 Stacked PR 迁移 |

## 审计报告（Audit）

放在 `rfc/audit/` 目录，沿用 4 位补零前缀（`audit/0001-xxx.md`），记录针对 `beaver` 主仓的系统性审计基线、实证复盘与代码去留盘点。

| 编号 | 标题 | 基线 | 状态 | 备注 |
| --- | --- | --- | --- | --- |
| `0001` | [Batata 弃用 Beaver 复盘与 `beaver` 全仓架构审计](audit/0001-batata-migration-postmortem-and-codebase-audit.md) | `beaver@8bd3a606` · `batata@712bffa` | Audited | 复盘 Batata 两阶段弃用过程、6 条结构性病因，以及 237 个源码文件 / 33,783 行模块的保留与裁撤清单 |

## 提案流程

1. 复制 [0000-template.md](0000-template.md) 为 `<NNNN>-<short-slug>.md`，在顶部填写作者、日期、状态（`Draft`）与关联基线。
2. 发起 PR 供维护者与下游用户评审，状态更新为 `In Review`（评审稿可先以 `In Review` 合入主干便于引用与拆解子任务）。
3. 达成一致后将状态更新为 `Accepted`；对应实现合入 `main` 后更新为 `Implemented` 并补充 PR 链接。
4. 保持文档本身与实现一样简洁，尽量附可核验的代码路径、实测数据与边界条件，不堆砌空泛表述。
