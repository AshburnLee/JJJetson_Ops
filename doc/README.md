# JJJetson_Ops 文档索引

文档按用途分三类；新增时请放入对应目录，并在 roadmap / conventions 中加链接。

## design/ — 设计 / 架构

Phase 蓝图、模块边界、生命周期、编码架构决策。

| 文件 | 内容 |
|------|------|
| [phase1_lifecycle.md](design/phase1_lifecycle.md) | Phase 1 TransformerRunner Session |
| [phase2_lifecycle.md](design/phase2_lifecycle.md) | Phase 2 Loader / Model / Engine / Sampler；落地 Tokenizer + 量化显存（§2.3 Model immutable 语义） |
| [header_cpp_layout.md](design/header_cpp_layout.md) | `.h` / `.cpp` 分工（opaque vs POD） |
| [error_handling.md](design/error_handling.md) | 生产路径错误码：成功 0、失败 -1，失败不 advance KV |
| [pre_ln_vs_post_ln.md](design/pre_ln_vs_post_ln.md) | Pre-LN vs Post-LN 选型 |

## guide/ — 细节理解 / 数据流

API 契约、算子 device API、集成数据流、walkthrough 示例。

| 文件 | 内容 |
|------|------|
| [transformer_runner_device_api.md](guide/transformer_runner_device_api.md) | TransformerRunner C/Python API + KV layout |
| [attention_runner_integration.md](guide/attention_runner_integration.md) | Attention 段 layout / KV / FA 数据流 |
| [elementwise_device_api.md](guide/elementwise_device_api.md) | Elementwise 算子 |
| [rope_device_api.md](guide/rope_device_api.md) | RoPE 算子 |
| [fa_device_api.md](guide/fa_device_api.md) | Flash Attention 算子 |
| [rms_norm_device_api.md](guide/rms_norm_device_api.md) | RMSNorm / fused add |
| [qkv_pack_fp16_device_api.md](guide/qkv_pack_fp16_device_api.md) | Q pack fp16 过渡 |
| [moe_pipeline_example.md](guide/moe_pipeline_example.md) | MoE pipeline 小例 |
| [moe_dispatch_example.md](guide/moe_dispatch_example.md) | MoE dispatch 小例 |

| [inference_engine_device_api.md](guide/inference_engine_device_api.md) | InferenceEngine C/Python API + prefill/decode + token/hidden 路径 |
| [fixture_structure.md](guide/fixture_structure.md) | Weight fixture 目录：`config.txt` / `manifest.txt` / `.f32` 格式与 tensor 命名 |
| [hf_llama_weight_map.md](guide/hf_llama_weight_map.md) | HF Llama 名映射；步骤 4 切片、dump logits、Engine 对比 |
| [understand_safetensors.md](guide/understand_safetensors.md) | 读本地 HF checkpoint：config.json；safetensors 为何 safe、文件三截宏观切片 |
| [stream_safetensors_load.md](guide/stream_safetensors_load.md) | 22 层流式 load、callback 函数指针、Orin 上 OOM 与 NaN 的记录 |
| [generate_loop_device_api.md](guide/generate_loop_device_api.md) | GenerateLoop + Sampler（CUDA top-k/top-p/temperature）；NVTX 树 |
| [tokenizer_api.md](guide/tokenizer_api.md) | 引擎外 Tokenizer：encode / decode / generate_text（Python） |
| [orin_vram_budget.md](guide/orin_vram_budget.md) | Orin 显存账 + `vram_probe_me` 探针 API |
| [freq_probe.md](guide/freq_probe.md) | CPU/GPU 实时频率 vs max（`freq_probe_me`，可与 vram 一起打点） |
| [power_probe.md](guide/power_probe.md) | INA3221 VDD_IN 整机功率（`power_probe_me`） |
| [sampler-temperature.md](guide/sampler-temperature.md) | Sampler temperature：控制什么、为何需要、与 top_k 关系 |
| [sampler-top-p.md](guide/sampler-top-p.md) | Sampler top-p（nucleus）：在干什么、与 top_k/temperature 组合 |

## debug — 排查记录

| 文件 | 内容 |
|------|------|
| [debug-e2e.md](debug-e2e.md) | Engine vs HF logits：T=1 / embed / FA 末 tile 切开排查 |

## 仓库根目录 — 参考 / 性能

性能基线、优化点备忘，非 lifecycle 主图纸。文件在 `JJJetson_Ops/` 根目录。

| 文件 | 内容 |
|------|------|
| [perf-infer.md](../perf-infer.md) | 22 层产品脚本墙钟（E0 / E1） |
| [perf-ops.md](../perf-ops.md) | 算子 kernel 实现要点和 duration |
