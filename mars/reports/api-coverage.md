# 函数 API 覆盖率清单（api-coverage，四态）

> 口径：函数 API = 本包对外暴露的函数/接口面（厂商参照模块面：5 模块）。
> 覆盖率 =（支持 + 转支持）/（支持 + 转支持 + 不支持）；「初判不支持」不计入分母。
> 验证方式：Mars GPU 真卡；测试代码 `mars/tests/test_api_contract.py` +
> `test_spargeattn.py`，一键 `bash mars/tests/run_all.sh`。

**覆盖率：6/10 = 60.0%**（支持 6，不支持 4，初判不支持 0，转支持 0）

## 支持（✅，真卡验证通过）

| # | API | 说明 | 验证方式/结果 |
|---|---|---|---|
| A1 | `spargeattn(q, k, v, topk, simthreshd1, pvthreshd, attention_sink, tensor_layout, is_causal, sm_scale, return_lse, **kwargs)` | 顶层接口；参数/默认值/断言与参照逐项一致 | test_api_contract.py + test_spargeattn.py 主网格 20 配置全 PASS |
| A2 | `spargeattn_qk_int8_pv_fp16(...)`（triton.core） | 核心实现（quantize → block-map → 单绑定）；smooth_k / quantization_backend / return_lut 参数签名同参照 | test_api_contract.py：smooth_k=False 确定性、quantization_backend 接受（恒 Triton 路径，与参照一致）、主网格全 PASS |
| A3 | `sparge_attn_cuda.qk_int8_sv_f16_accum_f32_attn(q_int8, k_int8, v, q_scale, k_scale, is_causal, mask, pvthreshd)` | 单 pybind 绑定（htcore 原生内核入口） | stage E 直绑 + 门控测试（mask bool/pvthreshd 标量/GQA 整除/head_dim 128/末维连续）全 PASS |
| A4 | `logger.mha_log` / `sparge_attn_interface.mha_debug_print` | 日志接口 | test_api_contract.py：mha_log 发射、mha_debug_print 默认 False（MHA_DEBUG_PARA 环境变量门控同参照） |
| A5 | `spargeattention.__version__` | 版本串 "2.0.1" | test_api_contract.py surface 检查 PASS |
| A6 | head_dim padding 契约（64<D<128 pad→128 + 输出切回 head_dim_og） | 修复参照缺陷 6 后按 docstring 契约 | D=96 宽度 96 + 数值 vs 参考 ≤5e-3（maxerr 2.0e-4）；D≤64 报错文案逐字；D>128 ValueError |

## 不支持（❌，原因具体）

| # | 项 | 不支持原因 |
|---|---|---|
| A7 | `tensor_layout="HND"` | NHD-only 断言（`assert tensor_layout == "NHD"`）——参照契约逐项保留（HND 输入经调用方 rearrange） |
| A8 | varlen 路径 | 上游 varlen 功能在参照模块面外（范围裁剪，docs/PORT-DIFF.md） |
| A9 | 反向（backward） | 仅前向交付（参照模块面无；上游反向未随移植） |
| A10 | `return_lut=True`（公开层） | 公开接口不暴露 LUT 路径（参照模块面契约；内部核保留见 ops-coverage O8） |

## 初判不支持（⏳，待深挖）

（无）

## 转支持（⬆️）

（无）

## 附：参照缺陷修复后的行为面（本包支持，参照崩溃/矛盾组合）

| 组合 | 参照行为 | 本包 | 验证 |
|---|---|---|---|
| GQA + return_lse + smooth_k | RuntimeError（lse_correction 形状崩溃，缺陷 4） | 正常返回 | maxerr 3.9e-4（test_spargeattn.py） |
| per-head topk/simthreshd1 张量 | NameError（缺 Tensor import，缺陷 7） | 正常返回 | test_api_contract.py + test_spargeattn.py PASS |
| return_lse=False | 恒返回元组（缺陷 5） | 单 tensor（docstring 契约） | test_api_contract.py PASS |
| identity 型 V | ATU trap（缺陷 3） | 正常（maxerr 6.1e-5） | test_spargeattn.py PASS |