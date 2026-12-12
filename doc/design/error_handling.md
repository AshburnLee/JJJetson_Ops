# 生产路径错误处理

唯一机制：**C 生产 API 返回 `int`，成功 0，失败 -1。禁止 `exit()`，禁止 `void` 打完 stderr 当成功。**

调用方必须看返回值。失败时 Engine / Runner **不得** `kv_cache_advance_len`。GenerateLoop 已经在 `ie_forward_token_sample != 0` 时停并返回 -1，这条链才能接到。

## 谁必须返回 int

~~~
linear_forward_device / linear_forward_device_f16w
        │
        ▼
transformer_layer_linears_forward_device
        │
        ▼
ie_forward_device  /  transformer_runner_forward_device
        │
        ▼
ie_forward_token_sample  ->  generate_loop_run
~~~

例：`linear_forward_device_f16w` 的 `cublas_handle` 是空指针，函数返回 -1，hidden 保持调用前的内容。layer 收到 -1 立刻返回 -1。`ie_forward_device` 不执行 `kv_cache_advance_len`，`cache_len` 仍是本步开始时的值。GenerateLoop 看到 sample 失败，停止生成。

## 检查宏

| 宏 | 用在哪 | 失败时 |
|----|--------|--------|
| `CUDA_CHECK_RETURN` / `CUBLAS_CHECK_RETURN` / `LAUNCH_CHECK_RETURN` | 返回 `int` 的生产函数 | `fprintf` 后 `return -1` |
| `CUDA_CHECK` / `CUBLAS_CHECK` / `LAUNCH_CHECK` | 仍是 `void` 的测试 host 包装、create/destroy | 仍 `exit`（尚未迁完） |

生产 forward（Linear / RMSNorm / RoPE / FA / KV append / SwiGLU / embed / lm_head / sampler / Engine / Runner）必须用会 `return -1` 的那一组。create/destroy 和 MoE 测试包装可以后迁。

## 失败后 KV

layer 里顺序仍是 append K/V，再 FA。FA 失败时这一层已经写过 `cache_len` 后面的槽，但 `cache_len` 没加。Engine 返回 -1 之后，调用方若要再 generate，必须 `reset_engine`。不要把失败当成成功继续 decode。

## 测试包装

`linear_forward_host` 仍是 `void`。device 返回 -1 时它不再把 GPU 上的未定义值拷回 host，打完 stderr 就返回。Python binding 不改签名。
