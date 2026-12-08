# GenerateLoop / Sampler Device API（Phase 2 token 出环）

C 头文件：`src/engine/generate_loop.h`，实现：`src/engine/generate_loop.cpp`。Python 模块：`generate_loop_me`。

**四模块边界、GenerateLoop 在 lifecycle 里的位置**见 [`../design/phase2_lifecycle.md`](../design/phase2_lifecycle.md) 第 4 节。Engine 单步 forward 语义见 [`inference_engine_device_api.md`](inference_engine_device_api.md)。本文说明：**在已有 Engine session 上，如何把 prompt 跑成一串新 token**，以及 Sampler 各策略的契约（temperature / top-k / top-p 已实现）。

---

## GenerateLoop 和 Sampler 分别管什么

Engine 做完一步 forward 后，GPU 上有一份 logits。**Sampler** 的工作是把 `[vocab]` 的 logits 变成一个 `next_token_id`（kernel 在 `src/cuda/sampler_*.cu`，由 Engine `forward_token_sample` 调用）。**GenerateLoop** 则负责 [何时 prefill、何时 decode、循环几次、什么时候停]——每步只调 Engine 拿到一个 token id，再喂回下一步 decode。

GenerateLoop **不** create/destroy Engine，**不**持有 KV 或权重。调用方必须先：

~~~python
model = transformer_model_me.create_model(**cfg)
transformer_model_me.load_weights_from_fixture(model, fixture_dir)
engine = inference_engine_me.create_engine(model)
out = generate_loop_me.generate(engine, prompt_ids, max_new_tokens)
~~~

GenerateLoop 只借用 `InferenceEngine*`；session 里 KV 的增长、reset、destroy 仍由 Engine API 管。

---

## 一次 generate 在内部怎么跑（具体数字）

假设 prompt 长度 `prompt_len=3`，`max_new_tokens=2`，`eos_token_id=-1`（不启用 EOS 早停），`cache_len` 从 0 开始。

**Step A — prefill**

`prompt_len=3` 时只有一段，`generate_loop_run` 把 `prompt_token_ids[0..2]` 交给 `ie_forward_token_sample`：H2D 进 Engine pool，forward，在 GPU **最后一列** logits 上采样，D2H 一个 token id。此时 `kv_cache_len` 变为 3。

生产 FA 一次最多吃 16 个 query（`FA_DOUBLE_BUFFER_MAX_Q_TOKENS`）。prompt 更长时，GenerateLoop 在 C++ 里按段写 KV。例如 24 个 token：先 `ie_forward_token_last_logits` 写 `[0, 16)`，再 `ie_forward_token_sample` 写 `[16, 24)`。中间段不采样、不把整张 logits 搬回 host。调用方仍然一次交出整段 prompt。

**Step B — 第一个新 token**

采样结果写入 `out[0]`（默认 `top_k=1` greedy）。

**Step C — decode 第 1 次（T=1）**

用 `next` 作为唯一输入 token，`pos_offset = kv_cache_len()`（此时为 3），再调 `forward_token_sample` -> `out[1]`。

此时 `kv_cache_len` 变为 4。公式：`len(prompt) + num_generated - 1`（prefill 后已含 prompt 全长，decode 每步 +1）。

**Step D — 停止**

- 已生成 `max_new_tokens` 个 -> 返回；
- 或某步 `next == eos_token_id`（且 `eos_token_id >= 0`）-> 提前返回，已生成长度可能小于 `max_new_tokens`。

token / logits / hidden / out_token 在 `ie_create` 按 max_seq 一次分配；T=1 layer workspace 也在 create 预热。GenerateLoop 的 decode 每步只调 `forward_token_sample`；长 prefill 的中间段走 `forward_token_last_logits`。并行 top-k/top-p 仍是 TODO(perf-*)。

---

## 末 token logits slice（已实现）

prefill 时 Engine 一次产出 `[vocab, T]` 的 logits，但采样只需要**最后一个输入位置**上的分布（预测 [下一个 token]）。
`ie_forward_token_sample` 在 GPU 上切末列再采样：

~~~
d_logits_last = d_logits + vocab_size * (num_tokens - 1)
~~~

decode 时 `T=1`，末列即唯一列，prefill 与 decode 路径统一走 [末列 slice -> Sampler]。

---

## Sampler API

Sampler 在 **GPU 末列 logits** 上运行（`sampler_top_k_device`）；Python `sampler_top_k_host` 仅为测试 wrapper（H2D -> device -> token）。

### greedy（`top_k == 1`，已实现）

`top_k == 1` 时走 `sampler_greedy_kernel` 并行 argmax；不单独暴露 `sampler_greedy_host`。
由 `generate_loop_me.generate(..., top_k=1)` 或 `sampler_top_k_host(..., top_k=1)` 使用。

**测试**：`tests/test_generate_loop.py`；单步 logits 对比见 `tests/test_inference_engine_forward_token.py`。

### temperature（已实现，并入 `sampler_top_k_*`）

对 top-k 候选 logits 在 softmax 前除以 `temperature`；`top_k == 1`（greedy）时 T 无效果。
**语义**见 [`sampler-temperature.md`](sampler-temperature.md)。

~~~c
int sampler_top_k_device(void *stream, const float *d_logits, int vocab_size, int top_k,
                         float temperature, uint64_t seed, int *d_out_token);
int sampler_top_k_host(const float *logits_host, int vocab_size, int top_k, float temperature,
                       uint64_t seed);
~~~

Python：`generate_loop_me.sampler_top_k_host(logits, top_k, seed=0, temperature=1.0)`；
`generate(..., temperature=1.0)` 透传至每步采样。

### `sampler_top_k_host` / `sampler_top_k_device`（已实现）

CUDA 算子：`src/cuda/sampler_top_k.{h,cu}`。在 **device logits [vocab]** 上做 top-k + softmax/T + 采样；`top_k == 1` 走并行 greedy kernel（忽略 temperature）。

GenerateLoop 生产路径：`ie_forward_token_sample` 在 GPU 末列 logits 上调用 `sampler_top_k_device`（或 top_p），只 D2H **token id**（不再 D2H 整段 vocab）。

Python 测试：`generate_loop_me.sampler_top_k_host`（内部 H2D -> device -> token）。

**TODO(perf-topk)** — `top_k > 1` 的性能债（代码内同 tag，便于 grep）：

- 现状：`sampler_top_k_kernel` 使用 `<<<1, 1>>>`，仅 1 个 thread 顺序扫完整个 vocab，再 softmax + 采样。功能正确，但 GPU SM 几乎空闲；大词表连续 decode 时 launch 开销 + O(vocab) 单线程会成为瓶颈。
- `top_k == 1` 不受影响：走 `sampler_greedy_kernel`（256 线程并行 argmax）。
- 目标：多 thread 分块维护 local top-k 再 block merge；或 CUB/thrust select-k；长期对齐 vLLM/SGLang 的 fused top-k + top-p + sample kernel。
- 相关文件：`src/cuda/sampler_top_k.cu`（kernel + launch）、`src/engine/inference_engine.cpp`（`forward_token_sample` 调用点）；roadmap 模块 4 生产化 / Phase 2.6。

### `sampler_top_p_host` / `sampler_top_p_device`（已实现）

CUDA 算子：`src/cuda/sampler_top_p.{h,cu}`。nucleus sampling：temperature -> softmax -> 按概率降序累加至 `top_p`（至少 1 个 token）-> 在 nucleus 内采样。
**语义与组合规则**见 [`sampler-top-p.md`](sampler-top-p.md)。

~~~c
int sampler_top_p_device(void *stream, const float *d_logits, int vocab_size, float top_p,
                         float temperature, int top_k, uint64_t seed, int *d_out_token);
int sampler_top_p_host(const float *logits_host, int vocab_size, float top_p, float temperature,
                       int top_k, uint64_t seed);
~~~

`top_k`：当 `0 < top_k < vocab_size` 时先截断候选（与 top-k 同上限 128）；`top_k==0` 表示全词表 nucleus。

GenerateLoop：`top_p < 1` 时走 `sampler_top_p_device`；`top_p == 1` 走 `sampler_top_k_device`（与仅设 top_k 等价）。

Python 测试：`generate_loop_me.sampler_top_p_host`（内部 H2D -> device -> token）。

**TODO(perf-topp)** — `top_p < 1` 的性能债（代码内同 tag，便于 grep）：

- 现状：`sampler_top_p_kernel` 使用 `<<<1, 1>>>`，单 thread 扫 vocab、O(n^2) 选择排序、每步 `cudaMallocAsync` probs/indices 临时 buffer。功能正确，大词表连续 decode 时成为瓶颈。
- 目标：并行 softmax + sort（CUB/thrust）、nucleus mask + sample；长期与 top-k 合并为 fused kernel（vLLM/SGLang 方向）。
- 相关文件：`src/cuda/sampler_top_p.cu`（kernel + launch + temp alloc）、`src/engine/inference_engine.cpp`（`forward_token_sample` 调用点）；roadmap 模块 4 生产化 / Phase 2.6。详见 [`sampler-top-p.md`](sampler-top-p.md)。

### 策略组合

生产常见组合：`temperature` + `top_k` / `top_p`。三者均已接入 `generate_loop_run`：

- `top_p == 1`（默认）：`sampler_top_k_device`（`top_k==1` greedy，`top_k>1` top-k 采样）
- `top_p < 1`：`sampler_top_p_device`（可配合 `top_k` 预截断）

---

## C API：`generate_loop_run`

~~~c
int generate_loop_run(InferenceEngine *engine,
                      const int *prompt_token_ids,
                      int prompt_len,
                      int max_new_tokens,
                      int eos_token_id,
                      int top_k,
                      float temperature,
                      float top_p,
                      uint64_t seed,
                      int *out_token_ids,
                      int out_capacity);
~~~

**参数**

~~~
参数              含义
──────────────────────────────────────────────────────────────────
engine            已 create、权重已 load 的 Engine；GenerateLoop 不 reset
prompt_token_ids  host 上 1-D prompt，长度 prompt_len
prompt_len        prompt token 个数，必须 > 0
max_new_tokens    最多生成几个新 token（不含 prompt）
eos_token_id      >=0 时遇该 id 早停；<0 表示禁用
top_k             >0；1 为 greedy；>1 为 top-k 采样（top_p==1 时）
temperature       >0；默认 1；softmax 前缩放 logits（top_k==1 greedy 时无效果）
top_p             (0,1]；默认 1；<1 时走 nucleus（sampler_top_p_device）
seed              传给 device RNG；0 用内部 mix 种子
out_token_ids     输出缓冲区；至少 max_new_tokens
out_capacity      容量；须 >= max_new_tokens
~~~

**返回值**

- 成功：写入的新 token 个数 `n`（`1 <= n <= max_new_tokens`）；
- 失败：`-1`（null 指针、权重未 load、forward 失败、超 `max_seq_len` 等）；原因见 stderr。

**边界**

- `prompt_len + max_new_tokens - 1` 不得超过 `ModelConfig.max_seq_len`；
- 不在内部调 `engine_reset`；若需新对话，调用方先 `ie_reset`。

---

## Python API：`generate_loop_me`

~~~python
generate(engine_handle, prompt_token_ids, max_new_tokens, eos_token_id=-1, top_k=1, seed=0, temperature=1.0, top_p=1.0) -> list[int]
~~~

- `prompt_token_ids`：非空 1-D `int32` numpy array；
- `max_new_tokens <= 0`：返回空 list（不报错）；
- 失败：抛 `RuntimeError`。

返回的是**新生成** token 列表，不含 prompt。KV 状态留在 Engine 内，可用 `inference_engine_me.kv_cache_len(engine)` 断言。

---

## 墙钟分段（`JJ_GEN_TIMING`）

`generate()` 签名不变。产品脚本要拆 prefill / decode 时，在调用前设置环境变量 `JJ_GEN_TIMING=1`。`generate_loop_run` 会在成功返回前向 stdout 打一行：

~~~
timing prefill_ms=1200.0 decode_ms=6300.0 decode_steps=63 decode_ms_per_token=100.00 decode_tokens_per_s=10.00
~~~

含义：

~~~
字段                     量的是什么
────────────────────────────────────────────────────────────────
prefill_ms               写完 prompt KV，并 sample 出第一个新 token
decode_ms                之后每一次 T=1 的 sample；不含 tokenizer.decode
decode_steps             实际跑了几次 decode，等于写入个数减 1
decode_ms_per_token      decode_ms / decode_steps
decode_tokens_per_s      decode_steps / (decode_ms / 1000)
~~~

第一个新 token 算在 prefill 里，所以 `max_new=64` 且没有提前 EOS 时，`decode_steps` 是 63。load（`create_model` 到 `create_engine`）由 `py/run_tinyllama_22layer.py` 自己用 `time.perf_counter()` 打印 `timing load_ms=...`。单测默认不设这个变量，因此不会多打这一行。


---

## NVTX 时间线（`./build_all.sh --nvtx` 后才有事件）

默认编译是空操作。打开 `ENABLE_NVTX` 后，只打最外层组件、最外层步骤，以及 decode
循环里每一步的 `decode_step`。不在 `ie_forward_token_device` 再打 `forward`：那块跟
`decode_step` 几乎一样长（差的是 sampler + D2H 一个 id）。不拆 `q_linear` / `malloc` / `layer_N`。

GenerateLoop 路径（fixture，嵌套）：

~~~
create_model          Model 组件：分配权重槽 + RoPE cache
load_fixture          Loader：读 fixture 目录到 host（不碰 GPU）
load_weights          步骤：整份权重 H2D
create_engine         Engine 组件：stream / cublas / KV / FA staging
generate              步骤：一次 generate_loop_run
  prefill             步骤：prompt 按 FA 上限切段写 KV + 末段 sample
  decode              步骤：后续 T=1 循环（一条长色块，约等于 decode_ms）
    decode_step       一步：forward_token_sample（含 embed/N 层/lm_head、采样和 D2H）
~~~

22 层产品脚本 / 切片走 Python `load_weights_from_safetensors_hf_llama` 时，中间不是
`load_fixture` + `load_weights`，而是一块 `load_hf_llama_stream`：读一张表就 H2D，
NVTX 不再另打 `load_weights`。`prompt_len=24` 时 `prefill` 里是两段 Engine 单步
（先 T=16 的 `last_logits`，再 T=8 的 `sample`），时间线上没有嵌套的 `forward` 色块。

HF 切片 logits 单测没有 generate / prefill / decode，create_engine 之后直接进 Engine 单步。

第一次 `cudaMalloc` 的 CUDA context 冷启动会算进 `create_model`。
Python 写 fixture、`import *.so` 不在这棵树上（nsys 自己的 `dlopen`）。

主机侧单线程推 Engine。`ENABLE_NVTX` 打开后，该 OS 线程改名为 `my_engine`（nsys 线程行，不再叫 python）。

第一次进入我们的 C++（通常是 `create_model`）会打一条紫色瞬时 mark `engine_start`，不是 range：这条竖线之后才是业务。
`destroy_model` 把权重 / RoPE / embed 拆完后打一条橙色瞬时 mark `engine_end`：这条竖线之前是 create -> load -> generate -> destroy，之后是 Python 收尾。

---

## 与 Engine 的分工（调用关系）

~~~
调用方
  |  create Model + load + create Engine
  v
generate_loop_me.generate(engine, prompt, max_new, eos)
  |
  |- prefill（按 FA 上限 16 切段）
  |    中间段: ie_forward_token_last_logits(T<=16，只写 KV)
  |    末段:   ie_forward_token_sample(剩下的 T，写出第一个新 token)
  |    例：prompt_len=24 -> 先 T=16 last_logits，再 T=8 sample
  |- decode x (max_new-1): ie_forward_token_sample(T=1, pos=kv_cache_len)
       内部：last_logits + sampler_top_k/top_p_device + D2H 1 个 int

Engine 细节（pos_offset、KV、layout）不在本文重复；见 inference_engine_device_api.md。
~~~

GenerateLoop **不**调用 `ie_forward_token_host`；host token 单步测试走 Engine binding，GenerateLoop 走 `forward_token_sample`。

---

## 停止条件与 KV 末态

**max_new_tokens**
硬上限：循环最多写出这么多个新 token。

**EOS**
`eos_token_id >= 0` 时，某步采样结果等于该 id 立即停止；**该 EOS token 计入**已生成列表。
测试做法：先 `generate(..., 1)` 拿到第一个 token 当作 `eos_id`，`reset_engine` 后再 `generate(..., 10, eos_token_id=eos_id)`，应只返回 1 个 token 且 `kv_cache_len == len(prompt)`。见 `tests/test_generate_loop.py`。

**KV 长度**
prefill + 生成 `n` 个新 token 后（未 EOS 截断）：`kv_cache_len == prompt_len + n - 1`。
EOS 在第 1 个新 token 就触发时：`kv_cache_len == prompt_len`（decode 未再跑）。

---

## 测试与 ref

~~~
场景                          测试文件
────────────────────────────────────────────────────────────
generate binding e2e          tests/test_generate_loop.py
Engine 单步 token->logits     tests/test_inference_engine_forward_token.py
hidden 路径（无 GenerateLoop） tests/test_inference_engine_forward.py
文本 e2e（encode/decode）     tests/test_text_generate_e2e.py
~~~

GenerateLoop 本身仍吃 token id。文本进出走引擎外正式入口 `py/hf_tokenizer.py`（`generate_text`）；契约见 [`tokenizer_api.md`](tokenizer_api.md)。id 级 binding 测试仍用手写 / 随机 id + fixture 权重。

---

## 生产化

已做：Engine BufferPool + `forward_token_last_logits` + `forward_token_sample`。
GenerateLoop 只留循环 + stop，不碰 CUDA。

仍未做：**top_k>1 / top_p<1 为 TODO(perf-*) 单线程 kernel**。

见 lifecycle 第 4.4 节。

---

## 相关文件

~~~
类型              路径
────────────────────────────────────────────────────────────
实现              src/engine/generate_loop.{h,cpp}
Python binding    src/bindings/generate_loop_binding.cpp
生命周期          doc/design/phase2_lifecycle.md（第 4 节）
Engine API        doc/guide/inference_engine_device_api.md
文本入口          py/hf_tokenizer.py；doc/guide/tokenizer_api.md
e2e 测试          tests/test_generate_loop.py；tests/test_text_generate_e2e.py
~~~
