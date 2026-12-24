# basic_attn — 块稀疏量化注意力基础用例

## 运行

```bash
CUDA_VISIBLE_DEVICES=1 HPCC_PATH=/opt/hpcc \
PYTHONPATH=$HOME/fa-venv/lib/python3.12/site-packages \
$HOME/venv-sparge/bin/python run_demo.py
```

## 内容

- 输入：B=1、S=512、H=8、D=128，fp16，固定种子（seed=7）；
- 调用：`spargeattn(q, k, v, topk=0.8, is_causal=False)`——均值池化/余弦相似度/
  top-cdf 块选择 + INT8-QK/FP16-PV 原生内核全管线；
- 对照：稠密 fp32 注意力（信息项——块稀疏 + INT8 量化有内禀残差）；
- 输出：`results.json`（shape/dtype/finite/最大绝对误差/torch 版本；设备名泛称化）。

## 预期输出

`output.finite=true`、`output.dtype=float16`、`output.shape=[1,512,8,128]`、
`max_abs_err_vs_dense_fp32` 为 O(1) 以内（稀疏+量化内禀误差，非缺陷）。

## 结果

见 [results.json](results.json)（真机实测输出）。