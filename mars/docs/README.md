# mars/docs — 项目文档索引

本目录存放 spargeattention-mars 移植项目的详细文档（规范见 mars-hpcc-github §6A.11）。

| 文件 | 内容 |
|---|---|
| [PORT-HISTORY.md](PORT-HISTORY.md) | 版本移植记录（表格化）+ 转支持记录 + 反哺去向 |
| [KNOWN-ISSUES.md](KNOWN-ISSUES.md) | 已知问题与规避（现象→根因→规避→影响版本→状态） |
| [PORT-DIFF.md](PORT-DIFF.md) | 相对上游 v2.0.1 / 相对厂商参照的移植差异清单（htcore 重写与厂商代码逐行保留口径） |
| [UPSTREAM-TRACK.md](UPSTREAM-TRACK.md) | 上游 main / tag 同步追踪 |
| [TESTS-USAGE.md](TESTS-USAGE.md) | mars/tests 测试脚本用法与结果判读；项目详细用法 |

覆盖率**摘要**与逐项支持/不支持**四态清单**在 `mars/reports/`
（[ops-coverage.md](../reports/ops-coverage.md) / [api-coverage.md](../reports/api-coverage.md)）。

维护技能：`mars-hpcc-github`（目录/文档规范）、`mars-hpcc-spargeattention`（项目专属）、
`mars-hpcc-offline-build`（真机构建验证方法论）。