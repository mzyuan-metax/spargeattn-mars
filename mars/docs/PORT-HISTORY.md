# PORT-HISTORY — 版本移植记录

## 版本记录

| 日期 | 上游版本/基线 | SDK 版本 | 适配改动 | 性能优化项 | 真卡验证结论 | 对应分支/tag |
|---|---|---|---|---|---|---|
| 2026-12-19 | thu-ml/SpargeAttn 2.0.1（main 基线功能面；上游无 v2.0.1 tag） | 3.10.2.6 | Python 5 模块对齐厂商参照模块面（NHD-only 断言/head_dim padding/smooth_k/bf16→fp16 V）；融合 Triton 量化器厂商代码逐行保留（hcTriton 3.6）；原生内核 htcore 重写（64-lane warp 行归约 Partialreduce64、16x16x16 MMA、plain smem、块稀疏 mask + pvthreshd 新增）；修复参照 4 项 Python 缺陷（return_lse 条件返回/lse_correction GQA 安全化/输出切回 head_dim_og/补 Tensor import） | 无（正确性优先，未调优） | 轨 1 136/136 PASS（vs 反量化精确稀疏参考，out ≤1.02e-3 / LSE ≤1e-6）；轨 2 oracle 可比 11 配置归因 11/11 PASS（偏差 100% 归因参照缺陷 1/2）+ 2 配置 VENDOR-FAIL（参照缺陷 4） | main / 2.0.1（同 SHA 462f62a） |
| 2026-12-25 | 同上（功能测试闭环迭代） | 3.10.2.6 | 功能测试闭环：mars/tests/ 一键 runner（env_probe/track1/pipeline_ops/api_contract/vendor_so/oracle_grid 六步）；新增块选择管线逐环节对拍（池化/余弦/top-cdf/量化/原生内核直绑）、API 契约面测试、厂商 .so Arch1000 符号口径核验；mars/ 目录规范全套（docs/reports/benchmarks/samples/scripts） | 基线建立：HCFLASH 同口径对照 + 块稀疏收益如实记录（PERF.md） | run_all.sh 全步 PASS（GPU1 真卡）；track1 136/136、pipeline_ops 全 PASS、api_contract 全 PASS、vendor_so 11/11、oracle 归因全 PASS | main / 2.0.1 |

## 转支持记录

（无——本项目无「初判不支持→转支持」项；厂商参照缺陷 1/2/3 为**有意偏离**而非能力缺口，
见 PORT-DIFF.md「有意偏离」节。）

## 反哺去向

| 日期 | 类别 | 目标技能 | 经验摘要 |
|---|---|---|---|
| 2026-12-25 | ① 项目技能 | mars-hpcc-spargeattention | 功能测试闭环口径（六步 runner）、块选择管线逐环节对拍方法、厂商 .so Arch1000 符号口径核验法、NHD/padding 契约测试面 |
| 2026-12-25 | ② 平台技能 | mars-hpcc-dev-frameworks（hcTriton 节） | 融合量化器（fp16 tl.dot 128×128×128/64×128×64 + fp32 tl.sum + 运行期分支 + int8 存储）hcTriton 3.6 编译运行正常——量化器类融合核的可行性口径 |
| 2026-12-25 | ② 平台技能 | mars-hpcc-gpu-specs / mars-hpcc-dev-cpp | INT8 值 FP16 精确可表 + FP32 累加 = 逐位等价精确整数收缩（零新硬件依赖路线，与 sageattention-mars 同结论复现） |
| 2026-12-25 | ③ 项目规范 | mars-hpcc-github | （无新增规范建议；本轮按既有 §5A/§6A 执行） |