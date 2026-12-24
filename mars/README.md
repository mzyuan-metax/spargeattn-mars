# mars/ — 目录总说明

本目录存放 spargeattention-mars 移植项目的全部新增文件（上游源码树保持原始结构）。

## 子目录职责

| 路径 | 职责 |
|---|---|
| [README.md](README.md) | 本文件（目录说明与维护技能） |
| [QUICK_START.md](QUICK_START.md) | 详细编译/验证/运行步骤（根 README 只留代码块） |
| [ENV.md](ENV.md) | 真机环境快照（SDK/驱动/toolchain/venv/环境变量） |
| [PERF.md](PERF.md) | 性能基准与优化台账（SDK 同口径基线 + 块稀疏收益） |
| [PROMPT.md](PROMPT.md) | 完整移植/验证提示词 |
| [requirements.txt](requirements.txt) | 依赖单一事实源（精确版本） |
| [README.orig.md](README.orig.md) | 上游 README 备份 |
| [docs/](docs/) | 项目文档：PORT-HISTORY / KNOWN-ISSUES / PORT-DIFF / UPSTREAM-TRACK / TESTS-USAGE |
| [reports/](reports/) | 覆盖率摘要与四态清单（ops-coverage / api-coverage） |
| [ops/](ops/) | 算子明细（内核设计与逐算子验证索引） |
| [tests/](tests/) | 可复现测试代码（一键 runner：`bash tests/run_all.sh`） |
| [benchmarks/](benchmarks/) | 性能基准脚本与原始结果数据 |
| [samples/](samples/) | Demo 案例（一案例一文件夹） |
| [scripts/](scripts/) | install_deps.sh 等脚本 |

## 与根目录 README / AGENTS.md 的分工

- 根 `README.md` / `README_CN.md`：面向用户的门面（十节；编译/验证/运行只留代码块）；
- 根 `AGENTS.md`：约束、条件、过程描述、验证状态、审计记录（mars 版本标识与 SDK
  版本的仓内唯一载体）；
- 本目录：项目文档、测试代码、报告、基准与 demo 的落地处。

## 维护技能（仅列名，不随仓推送）

`mars-hpcc-github`（目录/文档/发布规范）、`mars-hpcc-offline-build`（离线真卡
构建验证方法论）、`mars-hpcc-spargeattention`（项目专属）、`mars-hpcc-audit`
（审计门禁）、平台技能底座（`mars-hpcc-dev-cpp` / `mars-hpcc-gpu-specs` /
`mars-hpcc-dev-frameworks`）。