# ENV — 真机环境快照

> 真机环境事实记录（无 IP/凭据）。约束、踩坑与过程见根目录 AGENTS.md。

## 硬件

| 项 | 值 |
|---|---|
| GPU | 2× Mars GPU（X 系列，htcore1000 架构） |
| 显存 | 64 GB HBM2e / 卡 |
| warp | 64 lane；16x16x16 原生 MMA；64 KB smem/block |

## 软件栈

| 项 | 值 |
|---|---|
| HTHPCC SDK | 3.10.2.6（`/opt/hpcc`） |
| 驱动 | Kernel Mode Driver 3.100.2（ht-smi 3.100.2） |
| 编译器 | htcc（`/opt/hpcc/htgpu_llvm/bin`）+ cu-bridge（`~/fa-cudir` 包装器：nvcc/gnu→cucc→htcc） |
| Python | 3.12.11（conda-forge） |
| torch | 2.13.1+torch2.13.1-hpcc3.10.2.6（`~/fa-venv`，经 PYTHONPATH 复用） |
| triton（hcTriton） | 3.6.0+mars3.10.2.6（同上） |
| flash_attn（HCFLASH 底座） | 2.6.3+torch2.13（`~/fa-venv`，PERF 基线对照用） |

## venv 布局

| venv | 用途 |
|---|---|
| `~/venv-sparge` | 本包 wheel 安装目标（隔离验证） |
| `~/fa-venv` | hpcc torch/triton 源（PYTHONPATH 复用，不安装进验证 venv） |
| `~/venv-sparge-vendor` | 厂商参照 wheel（oracle 对照，可选） |

## 环境变量（验证/运行口径）

```bash
export HPCC_PATH=/opt/hpcc
export PYTHONPATH=$HOME/fa-venv/lib/python3.12/site-packages
export LD_LIBRARY_PATH=/opt/hpcc/ompi/lib:/opt/hpcc/lib64:/opt/hpcc/lib:$LD_LIBRARY_PATH
# 运行期 libhtomp.so 解析另需：$HPCC_PATH/htgpu_llvm/lib（ mars 扩展 RUNPATH 指向构建机路径）
```

## 编译口径

```bash
export CUDA_HOME=$HOME/fa-cudir          # cu-bridge 包装器目录
export PATH=$CUDA_HOME/bin:$HPCC_PATH/htgpu_llvm/bin:/opt/hpcc/bin:$PATH
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=1200 MAX_JOBS=8 PYTORCH_NVCC=$CUDA_HOME/bin/nvcc
python setup.py bdist_wheel -d dist
```

## GPU 排队纪律

- 测试卡：GPU1（`CUDA_VISIBLE_DEVICES=1`）；
- 排队锁：`flock -w 7200 ~/.gpu-test.lock`（run_all.sh 自动持锁）；
- 测前 `ht-smi` 查空闲、测毕复核释放（无残留进程）。