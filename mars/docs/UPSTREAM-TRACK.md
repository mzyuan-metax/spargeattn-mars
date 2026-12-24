# UPSTREAM-TRACK — 上游同步追踪

上游：[thu-ml/SpargeAttn](https://github.com/thu-ml/SpargeAttn)（Apache-2.0）。
本仓版本分支 `2.0.1` 与 `main` 当前同基线（同 SHA，树一致）。

| 日期 | 上游 commit/tag | 本次同步/取舍 | 对拍结论 | 对应分支 |
|---|---|---|---|---|
| 2026-12-19 | main 基线（2.0.1 功能面；上游仓库无 v2.0.1 tag，API 面为 spas_sage_attn 系） | 初始移植：Python 面以厂商参照模块面为契约；上游内核范式（手写 PTX MMA）架构性不兼容 → htcore 重写；上游多出 API（spas_sage_attn 五 API/varlen/反向）裁剪 | 轨 1 136/136、轨 2 归因 11/11 | main / 2.0.1 |
| 2026-12-25 | 同上（无新版本） | 功能测试闭环迭代（无上游同步动作） | run_all.sh 全步 PASS | main / 2.0.1 |

## 追踪约定

- 上游 main 出现新 tag/功能面变更时：记录差异 → 评估是否移植（tag 分支不自动移植，
  需用户指明目标 tag，mars-hpcc-github §1A）。
- 上游 Python 面（spas_sage_attn 系）与本仓接口契约（spargeattn 系）不同构——
  同步时以厂商参照模块面为锚，上游作语义参照。