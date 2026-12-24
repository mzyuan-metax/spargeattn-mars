# ops/ — 算子明细

算子库项目（§6A.9）：算子测试脚本与算子验证明细索引。

## 算子面（本包交付的算子）

| 算子 | 载体 | 测试入口 |
|---|---|---|
| 融合量化器 `triton_bmm_pool_sim_simmean_fuse_quant`（均值池化+余弦相似度+sm_scale 烘焙+per-block INT8 量化一体） | hcTriton（厂商代码逐行保留） | [../tests/test_pipeline_ops.py](../tests/test_pipeline_ops.py) stage A/B/C |
| 块选择管线 `get_block_map_meansim_fuse_quant`（top-cdf + 低相似并集 + causal + sink；含 fill_causal_mask / fill_block_map Triton 核） | hcTriton（厂商代码逐行保留） | 同上 stage D |
| 块稀疏量化注意力内核 `qk_int8_sv_f16_accum_f32_attn`（INT8-QK 16x16x16 MMA + FP32 累加 + FP16-PV + mask 跳过 + pvthreshd + bottom-right causal + GQA + LSE） | htcore 原生重写（csrc/） | 同上 stage E + [../tests/test_spargeattn.py](../tests/test_spargeattn.py) 主网格 |

## 验证口径

- 逐环节对拍：池化（fp32 累加均值）/ 余弦 flags（Gram 阈值）/ int8 值与尺度
  （round-half-away）/ top-cdf mask（独立 torch 参考全等）；
- 内核 vs 反量化精确稀疏参考（fp16 计算噪声级门控）+ 厂商 oracle 归因；
- 覆盖率四态清单：[../reports/ops-coverage.md](../reports/ops-coverage.md)。

运行方式见 [../docs/TESTS-USAGE.md](../docs/TESTS-USAGE.md)。