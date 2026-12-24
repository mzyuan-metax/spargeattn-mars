# TESTS-USAGE — 测试脚本用法与结果判读

## 一键运行（推荐）

```bash
# 真机（Mars GPU；GPU 号可经 CUDA_VISIBLE_DEVICES 覆盖，默认 1）
bash mars/tests/run_all.sh
```

runner 行为：
- 相对路径自检（`$HERE/../..` 必须解析到仓库根，否则 rc=2）；
- 自动 export：`HPCC_PATH=/opt/hpcc`、`LD_LIBRARY_PATH`、`PYTHONPATH`
  （默认 `~/fa-venv/lib/python3.12/site-packages`，hpcc torch venv）、
  `CUDA_VISIBLE_DEVICES=1`；
- GPU 排队：整体持 `flock -w 7200 ~/.gpu-test.lock`（一次 re-exec，参数显式传递）；
- 六步：env_probe → track1 → pipeline_ops → api_contract → vendor_so → oracle_grid；
- vendor_so 在厂商 venv（`~/venv-sparge-vendor`）缺失时自动 SKIP；
  oracle_grid 同理（或 `SKIP_ORACLE=1`）；
- 末尾 SUMMARY；任何 FAIL/TIMEOUT → rc=1。

可调环境变量：`PYTHON`（默认 `~/venv-sparge/bin/python`）、`GPU_LOCK`、
`ORACLE_WD`、`STEP_TIMEOUT`（默认 3600s/步）、`SKIP_ORACLE`。

## 分步运行

```bash
export HPCC_PATH=/opt/hpcc
export PYTHONPATH=$HOME/fa-venv/lib/python3.12/site-packages
export LD_LIBRARY_PATH=/opt/hpcc/ompi/lib:/opt/hpcc/lib64:/opt/hpcc/lib
export CUDA_VISIBLE_DEVICES=1
PY=$HOME/venv-sparge/bin/python

$PY mars/tests/test_spargeattn.py       # 轨 1：vs 反量化精确稀疏参考（136 项）
$PY mars/tests/test_pipeline_ops.py     # 块选择管线逐环节（池化/余弦/量化/top-cdf/原生内核直绑）
$PY mars/tests/test_api_contract.py     # 公开 API 面 + 契约门控
$PY mars/tests/test_vendor_so.py        # 厂商 .so Arch1000 符号口径 + 模块面 + 行为探针
bash mars/tests/run_oracle_grid.sh [workdir]   # 轨 2：厂商 oracle 网格 + 偏差归因
```

## 结果判读

- **track1**：`TOTAL: PASS=136 FAIL=0`；门控 = out vs 反量化稀疏参考 ≤5e-3
  （fp16 计算噪声级）、LSE ≤2e-3、+inf 行模式全对；稠密 fp32 为信息项
  （稀疏+量化内禀误差，非 causal ≤2.0 / causal ≤10.0）。
- **pipeline_ops**：A 池化 maxerr ≤2e-2、B 余弦 flags 全等、C int8 值全等 +
  scales ≤1e-6、D top-cdf mask 与独立 torch 参考全等（含 sink/causal/topk=1.0/GQA
  结构性质）、E 原生内核直绑 vs 精确整数收缩参考 ≤5e-3。
- **api_contract**：NHD-only/dtype/device 门控、head_dim padding 契约
  （D≤64 报错文案逐字、D>128 ValueError、96 pad→切回）、return_lse 条件返回、
  绑定门控（mask bool/pvthreshd 标量/GQA 整除/末维连续）、per-head 张量超参、
  smooth_k/sm_scale/sink/causal 数值路径。
- **vendor_so**：Arch1000 符号 >0 且 Arch1500/1600 ==0、pybind/run_sparge/
  Flash_fwd_sparge_params/kernel traits 符号在位、厂商模块面一致、行为探针
  fp16 dtype + shape 契约。
- **oracle_grid**：`ORACLE_GRID: PASS=.. DEV(expected)=.. VENDOR-FAIL=.. MINE-FAIL=..`。
  **预期形态**（参照缺陷在案，AGENTS.md §5.2）：DEV + `ATTRIB: PASS`（偏差 100%
  归因参照缺陷 1/2）与 VENDOR-FAIL（参照缺陷 4 崩溃）为**预期**；仅 MINE-FAIL
  或归因失败 → rc 非零。

## 条件注释说明

- 厂商相关步骤（vendor_so/oracle_grid）在厂商 venv 缺失时自动跳过（SKIP），
  不阻塞纯本包验证。
- 测试输入全部为合成随机（固定种子），无外部数据依赖；无需联网。