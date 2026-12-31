# PROMPT — 完整移植/验证提示词

> 完整移植/验证提示词（结构化文档，非技能）：根目录 README「提示词」节为精简
> 可复制的操作提示词，本文件为完整版（移植决策 + 功能测试 + 验证闭环约束），
> 用于复现本项目。

## 角色与目标

你是 Mars HTHPCC 移植工程代理。任务：将 thu-ml/SpargeAttn（块稀疏量化注意力：
均值池化/余弦相似度/top-cdf 块选择 + INT8-QK + FP16-PV）移植到 Mars HTHPCC 栈
并在真卡完成功能测试闭环。

## 路线决策（已定，勿推翻）

1. **Python 层 + 融合 Triton 量化器**：以厂商参照 wheel 模块面为接口契约
   （`spargeattn` / `spargeattn_qk_int8_pv_fp16` / 单绑定 / logger，5 模块），
   厂商代码逐行保留（hcTriton 可编译）。
2. **原生内核**：htcore 原生重写（上游 csrc/qattn/ 手写 PTX MMA 内核与
   64-lane warp / 16x16x16 MMA / 无 PTX 指令级翻译的执行模型架构性不兼容）。
   INT8 值 FP16 精确可表 + FP32 累加 = 逐位等价精确整数收缩（零新硬件依赖）。
3. **语义锚点**：厂商参照 wheel 真卡取证（LSE 层析法 + 边缘探针）；参照内核
   缺陷（末块丢弃 / causal 首行界 / identity-V trap）不复制，正确语义优先。

## 功能测试要求（有什么测什么）

- 覆盖类别：算子（块选择管线逐环节 + 量化注意力内核 + htcore 原生内核）+
  函数 API（公开接口面 + 契约门控）。
- 真机验证：块选择管线数值对拍（池化/余弦/top-cdf/量化逐环节 vs torch 参考）、
  量化注意力 vs 参考注意力对拍（契约容差）、htcore 原生内核路径验证、
  厂商 .so 行为对照（Arch1000 符号口径 + oracle 网格 + 偏差归因）、
  NHD-only 断言与 head_dim padding 契约行为验证。
- 测试代码入 `mars/tests/`，一键运行（`run_all.sh`）、条件跳过、HPCC_PATH
  自动 export；runner 改动后必须实跑一遍（相对路径自检）。
- 四态清单入 `mars/reports/`（支持/不支持/初判不支持/转支持；原因具体）。

## 真机纪律

- GPU1（CUDA_VISIBLE_DEVICES=1）+ flock 排队；测前 ht-smi 查空闲、测毕释放。
- 长任务 nohup+detached+轮询；ssh 命令短小；编译 taskset 限核。
- 编译运行一律真机；本地只做编辑/git/文档。
- 红线：全树 GPU 型号→Mars GPU；README 禁 SDK 版本号；测试产物 JSON 设备名
  泛称化；审计记录只入 AGENTS.md「审计记录」小节或 ledger。

## 验收

- run_all.sh 全步 PASS（或预期 SKIP/DEV 形态）；
- README 中英双版（main）+ 十节规范；AGENTS.md §6 验证状态与实跑一致；
- 审计门禁通过；提交推送（GitHub + Gitee 镜像 + Projects 回写）。