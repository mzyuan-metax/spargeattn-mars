# QUICK_START — 编译 / 验证 / 运行详细步骤

根目录 README 的「编译 / 验证 / 运行」三节只保留可复制代码块；完整步骤、
环境口径与排错见本文件。

## 0. 环境

- Mars GPU 真机（Mars HTHPCC SDK + cu-bridge 工具链，环境快照见 [ENV.md](ENV.md)）。
- Python 3.12 venv：
  - `~/venv-sparge` —— 本包 wheel 安装目标（隔离验证 venv）；
  - hpcc torch venv（`~/fa-venv`，torch + hcTriton）——经 `PYTHONPATH` 复用；
  - `~/venv-sparge-vendor` —— 厂商参照 wheel（可选，仅 oracle 对照需要）。
- 关键环境变量：

```bash
export HPCC_PATH=/opt/hpcc
export CUDA_HOME=$HOME/fa-cudir            # cu-bridge 包装器目录（编译用）
export PATH=$CUDA_HOME/bin:$HPCC_PATH/htgpu_llvm/bin:/opt/hpcc/bin:$PATH
export LD_LIBRARY_PATH=/opt/hpcc/ompi/lib:/opt/hpcc/lib64:/opt/hpcc/lib:${LD_LIBRARY_PATH:-}
export PYTHONPATH=$HOME/fa-venv/lib/python3.12/site-packages   # torch/triton 复用
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=1200 MAX_JOBS=8
export PYTORCH_NVCC=$CUDA_HOME/bin/nvcc
```

## 1. 编译

```bash
cd spargeattention-mars
python setup.py bdist_wheel -d dist
# 产物：dist/spargeattention-2.0.1+spargeattention2.0.1.hpcc3.10.2.6-cp312-cp312-linux_x86_64.whl
```

注意：
- 编译走 cu-bridge 链（nvcc→cucc→htcc，目标 htcore1000）；htcc 拒绝
  `-gencode`/`--expt-*`/`--use_fast_math`/`--threads`（setup.py 未使用；torch 自动
  注入项由 cu-bridge 翻译）。
- 长构建用 `nohup setsid ... &` detached + 日志轮询（ssh 短连接纪律）；
  编译限核：`taskset -c 0-7 nice -n 10`。
- `SPARGE_LOCAL_VERSION` 环境变量可覆盖版本 local 段。

## 2. 安装

```bash
$HOME/venv-sparge/bin/pip install --no-index --no-deps --force-reinstall \
    dist/spargeattention-*.whl
```

## 3. 验证（一键）

```bash
# GPU 排队锁 + 六步套件（详见 mars/docs/TESTS-USAGE.md）
bash mars/tests/run_all.sh
# 可选：跳过厂商 oracle 网格
SKIP_ORACLE=1 bash mars/tests/run_all.sh
```

分步验证命令、门控容差与结果判读见 [../docs/TESTS-USAGE.md](../docs/TESTS-USAGE.md)。

## 4. 运行（Demo）

```bash
CUDA_VISIBLE_DEVICES=1 HPCC_PATH=/opt/hpcc \
PYTHONPATH=$HOME/fa-venv/lib/python3.12/site-packages \
$HOME/venv-sparge/bin/python mars/samples/basic_attn/run_demo.py
```

Python API 用法：

```python
from spargeattention import spargeattn
# q/k/v: [B, S, H, D] fp16/bf16，同一 cuda 设备，末维连续
out = spargeattn(q, k, v, topk=0.8, is_causal=False)
out, lse = spargeattn(q, k, v, topk=0.8, return_lse=True)
```

## 5. 排错

| 症状 | 处置 |
|---|---|
| `libhtomp.so: cannot open shared object file` | `LD_LIBRARY_PATH` 缺 `$HPCC_PATH/htgpu_llvm/lib`（见 ENV.md） |
| 队列创建挂起（`htkwCreateQueueBlock ioctl ... timeout`） | 目标卡有外部负载——`ht-smi` 查空闲后排队（flock）再跑 |
| H2D 后断言「末维连续」失败 | mars torch H2D 拷贝会重排布局——显式 `.contiguous()` 或目标设备构造 |
| `Unsupported head_dim` / `headdim must be 128` | head_dim 契约：D>64（64<D<128 自动 pad 到 128）；D≤64 不支持 |