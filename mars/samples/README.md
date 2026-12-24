# samples — Demo 案例总述

一案例一文件夹：可运行入口 + 运行结果 + 案例 README。

| 案例 | 说明 | 运行方式 |
|---|---|---|
| [basic_attn/](basic_attn/) | 块稀疏量化注意力基础用例：随机 fp16 输入 → spargeattn（topk=0.8）→ vs 稠密 fp32 参考误差摘要 | `python basic_attn/run_demo.py`（Mars GPU 真卡） |

通用前提：本包 wheel 已安装（`~/venv-sparge`）、torch/triton 经 PYTHONPATH 复用
（见 [../QUICK_START.md](../QUICK_START.md)）、`CUDA_VISIBLE_DEVICES` 指向空闲卡。

各案例 `results.json` 为一次真机运行的真实输出（设备名已泛称化）。