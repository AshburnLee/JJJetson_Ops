# Phase 2 顶层设计 — 实体模块

Phase 2 交付的是 单 request 完整生成链（embed -> N×Pre-LN block -> final norm -> lm_head -> 采样），对外暴露的是 InferenceEngine（session）与 TransformerModel（权重）。

**状态**：已实现并落地（模块 1-4 骨架 + Tokenizer + 22 层 F16 整模）。Phase 1 对照：[`phase1_lifecycle.md`](phase1_lifecycle.md)（同目录）。勾选以 **roadmap-phase2.mdc** 为准。落地之后的下一刀是 **opt-roadmap.mdc** 的 E1（F16w Linear 换 GEMM），不是 Phase 3 合批。

**组织原则**：Phase 2 按 **实体模块** 划分（Loader | Model | Engine | Sampler）；lifecycle 切面（资源、时序、forward、API）作为 **各模块内实现细节**，不再作为顶层 checklist 维度。落地另两块：**Tokenizer**（引擎外，文本 <-> id）与 **量化显存**（权重 FP16 已进 Orin；INT4 仅当 F16 仍放不下才做，当前已跳过）。清单与勾选见 **roadmap-phase2.mdc** 模块 5 / 6。

**目标**：单 request **加载权重 -> prefill -> decode -> 采样出 token**；多 layer。落地还要文本进出、整模不超 ~4GB。
Engine **再下一阶段**（热路径明显变快之后）：多请求合批，见 **roadmap-phase3.mdc** / 待写 `phase3_batching.md`。

---

## 0. 全局：模块关系与端到端时序

### 0.1 四模块 + 调用依赖

~~~
WeightLoader                TransformerModel           InferenceEngine          Sampler / GenerateLoop
  读模型文件/fixture  ──►    GPU 权重容器      ◄──引用──  session + 编排  ◄──调用──  logits → token
    输出 host tensor           immutable                 KVCache(N)               greedy / …
  name → tensor              embed / lm_head 权重       prefill/decode 调度
                             LayerWeights[N]

引擎外（落地模块 5，不进 GPU Engine）：
  Tokenizer / Detokenizer    文本 <-> token_ids     再交给 GenerateLoop

落地模块 6：Model 权重 dtype 从 F32 扩到 FP16 / INT4（immutable 边界不变）

Phase 1 复用：transformer_layer_linears_forward_device（Engine 内按 layer_idx 调用）
~~~

**依赖方向**：Loader → Model → Engine ← Sampler（Sampler 不持有 Model/Engine 内部状态）

### 0.2 端到端时序（跨模块）

~~~
[Loader] load(path) -> host tensors
[Model]  model_create + fill_weights -> TransformerModel on GPU
[Engine] engine_create(model)

# id 路径（模块 1-4）
[GenerateLoop] prompt_ids -> 新 token_ids

# 文本路径（模块 5，引擎外 Python）
[Tokenizer] encode(prompt) -> prompt_ids
[GenerateLoop] 同上
[Tokenizer] decode(new_ids) -> 文本
# 正式入口：py/hf_tokenizer.py 的 generate_text

[Engine] engine_destroy
[Model]  model_destroy
~~~

### 0.3 与 Phase 1 的边界

~~~
Phase 1                              Phase 2
─────────────────────────────────────────────────────────────────────────
TransformerRunner = session + 单层权重   Engine = session；Model = 权重
KVCache(num_layers=1)                 KVCache(num_layers=N)
手传 host 权重                         Loader 读模型文件
无 embed / lm_head / 采样              Model 含 embed/lm_head；Sampler 出 token
~~~

Phase 1 `TransformerRunner` 保留为单层测试基准；生产由 Engine 替代。

---

## 1. 模块 — WeightLoader

**职责**：模型文件 → host tensor + name 映射；**不**持有 GPU session，**不**做 forward。

**规划路径**：`src/model/weight_loader.{h,cpp}`、`model_config.h`

~~~
切面        内容
──────────────────────────────────────────────────────────────────
输入        文件路径（safetensors / gguf / fixture 目录）
输出        ModelConfig 校验过的 tensor 表；供 Model H2D
生命周期    无持久 GPU 对象；单次 load 调用栈
API         weight_loader_load_fixture / weight_loader_load_safetensors /
            weight_loader_load_safetensors_hf_llama；weight_load_result_*
~~~

**骨架（已实现）**
- [x] `ModelConfig` POD + `model_config_validate`
- [x] `HostTensor` / `WeightLoadResult` + `find` / `destroy`
- [x] load API 声明 + Python `weight_loader_me`（fixture / safetensors / HF 名映射均已接上，不再是返回 -1 的桩）

**实现细节**
- [x] fixture 路径（`config.txt` + `manifest.txt` + `.f32`）；格式说明见 [`doc/guide/fixture_structure.md`](../guide/fixture_structure.md)
- [x] **safetensors**（分步；见 roadmap 模块 1）
  - **定位**：safetensors 是真实模型权重的目标格式。步骤 1-4 都已勾完：可读、可 roundtrip、HF 名映射、2 层切片 logits 对齐。22 层 F16 整模走流式 `transformer_model_load_hf_llama_safetensors`，不再把整文件留在 host。Orin 显存不够全量 TinyLlama F32，数值回归仍用 1~2 layer F32 切片。
  - [x] 1 — Loader 只读格式（解析 `.safetensors` -> `HostTensor`；`safetensors_reader.cpp`；F32 / F16 / BF16->F16，见 §6.1）
  - [x] 2 — fixture roundtrip（fixture 导出 `.safetensors` + `test_fixture_safetensors_roundtrip`）
  - [x] 3 — HF 名映射（`hf_llama_weight_map.cpp` + `load_safetensors_hf_llama`；见 [`doc/guide/hf_llama_weight_map.md`](../guide/hf_llama_weight_map.md)）
  - [x] 4 — 真模型验证（TinyLlama / 1~2 layer 切片）
        dump / 对比命令见 [`doc/guide/hf_llama_weight_map.md`](../guide/hf_llama_weight_map.md)。排查见 [`doc/debug-e2e.md`](../debug-e2e.md)。
        ~~~
        同一份切片 model.safetensors（21 个 tensor，F32）
        |
        +-- HuggingFace 加载 -> 前向 [1,2,3,4] -> 存成 npy（ref）
        |
        +-- Engine Loader 加载 -> 前向 [1,2,3,4] -> 得到一张 logits
                                              |
                                              v
                                    只比这两张 logits 表
        ~~~
- [ ] gguf（若目标模型需要）
- [x] fixture 加载单测（`tests/test_weight_loader.py`）

---

## 2. 模块 — TransformerModel

**职责**：**immutable** GPU 权重与 model 级只读资源；被 Engine **引用**，不含 session / KV 状态。immutable 具体含义见 §2.3。

**规划路径**：`src/model/transformer_model.{h,cpp}`、`model_config.h`

### 2.1 资源

~~~
TransformerModel
  ├── ModelConfig
  ├── weight_dtype        F32（默认）或 F16；create 时定，见 §6.2
  ├── RopeCosSinCache
  ├── LayerWeights[N]     每层 d_w_q … d_w_post
  ├── d_embed             [vocab, hidden]
  ├── d_lm_head           [hidden, vocab]（可与 embed tied）
  └── d_w_final_norm
~~~

### 2.1.1 tied 与 untied：embed 和 lm_head 要不要共用一块权重？

生成一条 token 时，模型一头一尾各碰一次 [词表]：

- **入口 embed**：你给一个 token id（比如 42），模型去查表，得到长度为 hidden 的向量。可以理解为 [这个词读进来时长什么样]。
- **出口 lm_head**：最后一层算完 hidden 之后，要对照整张词表打分，得到每个词可能是下一个 token 的 logits。可以理解为 [当前状态最像哪个词]。

于是自然有两个权重矩阵：

| 名字 | 形状（本项目） | 干什么 |
|------|----------------|--------|
| embed | `[vocab, hidden]` | id -> 向量，查表 |
| lm_head | `[hidden, vocab]`（untied 时） | 向量 -> 词表分数，投影 |

**untied（`tie_word_embeddings=0`）** —— 各用各的表，两本词典

checkpoint 里 **embed 和 lm_head 是分开存的两块权重**。认字用 embed，猜下一个词用 lm_head，互不共用。

在本项目里：

- GPU 上分配 `d_embed` 和 `d_lm_head` 两块显存；
- load 时要分别 H2D `embed` 和 `lm_head`；
- forward 时 lm_head 走 `untied_lm_head_forward_device`，读 `d_lm_head`。

参数量多一块 `vocab * hidden`，但两个矩阵可以各学各的，约束更少。

**tied（`tie_word_embeddings=1`）** —— 认字和猜词共用同一本词典

很多 LLM（含 LLaMA 系）会把 **输出层和输入 embed 绑成同一张表**：`d_lm_head` 不再单独占一块，而是 **直接指向 `d_embed`**。

直觉：同一个词，[读进来] 和 [被预测出来] 最好用同一套向量表示；input 和 output 关于词表是对称的。

在本项目里：

- create 时 `d_lm_head = d_embed`，只 alloc 一块 embed 大小的显存；
- load 时 **只 load `embed`**，fixture 里可以没有 `lm_head`；
- forward 时 lm_head 走 `tied_lm_head_forward_device`，用的仍是 `d_embed`，公式是 `logits[v,t] = sum_h embed[v,h] * hidden[h,t]`。

省参数量，也是 LLaMA 等模型的常见默认。

**和代码的对应关系**

配置在 `ModelConfig.tie_word_embeddings` 里，**create model 时** 就定好了（与 checkpoint / fixture 的 config.txt 一致）：

~~~
tie_word_embeddings=0   -> untied，embed + lm_head 各一块
tie_word_embeddings=1   -> tied，d_lm_head == d_embed
~~~

`transformer_model_lm_head_forward_device` 内部只看 `model->lm_head_tied`：为 1 调 tied 路径，为 0 调 untied 路径。Engine 不用每次再传这个开关。

**和 immutable 的关系**

无论 tied 还是 untied，权重都在 load 时一次性 H2D，之后 forward 只读。tied 只是 [占几块显存、load 哪些 tensor 名字] 不同，不改变 [Model 权重冻结、session 在 Engine] 的边界。详见 §2.3。

### 2.2 生命周期

~~~
操作                                              行为
────────────────────────────────────────────────────────────────────────────
model_create + transformer_model_load_weights   H2D 全部权重（仅一次，immutable）；
                                                  rope cache 在 create 时构建
model_destroy                                     cudaFree 权重；须在引用它的
                                                  Engine 全部 destroy 之后
reset                                             无（immutable）
~~~

### 2.3 immutable 含义与模块边界

此处 **immutable** 是 **Model 在推理链中的角色**：权重在 load 之后固定，session 演化发生在 Engine，不在 Model。

**（1）权重内容不变**

- `transformer_model_load_weights` **仅可成功调用一次**；`weights_loaded` 置位后再次 load 返回失败。
- 无 `model_reset`、无换 checkpoint、forward 路径不修改 `d_w_*` / `d_embed` 等。

**（2）不含 session 状态**

~~~
                          TransformerModel          InferenceEngine（§3）
─────────────────────────────────────────────────────────────────────────
KV cache                  无                        有
cache_len / d_pos         无                        有
reset                     无                        engine_reset（新对话）
权重                      load 后固定               只读引用 Model
~~~

Model **不随 prefill/decode 演化**；变的是 Engine 里的 KV 与 session 计数。

**（3）生命周期：Engine 只读借用**

~~~
WeightLoader  →  host tensors
       ↓  transformer_model_load_weights（一次 H2D）
TransformerModel  →  GPU 权重冻结（immutable）
       ↓  只读指针引用（Engine 不 copy 权重、不 own Model）
InferenceEngine   →  prefill/decode（改 KV，不改权重）
       ↓
engine_destroy  →  释放 KV / pool；**不** destroy Model
       ↓
model_destroy   →  释放 GPU 权重（须在 Engine 全部 destroy 之后）
~~~

**tied embed / lm_head**：概念与 load/forward 行为见 §2.1.1；此处仅强调 `tie_word_embeddings=1` 时 `d_lm_head == d_embed`，仍是 load 时定型的同一块显存，语义上同样 immutable。

对齐 vLLM / SGLang：**权重常驻 GPU（Model）**，**session / KV 单独管理（Engine）**。

### 2.4 数据流（被 Engine 调用）

- **embed**：`d_token_ids -> d_hidden`
- **lm_head**：末 hidden -> `d_logits`（decode 要 logits 时）
- **layer 权重**：Engine 按 `layer_idx` 取 `LayerWeights[i]` 传入 Phase 1 layer 链
- **final norm**：`d_w_final_norm` 作用于末层 hidden

**embed / lm_head 交付摘要**：Model 从 [权重容器 + H2D] 扩展为能独立跑 embed 与 lm_head 的 device 算子，并验证了 `token -> hidden -> logits` 数据流的两端；Engine 级完整 forward 待 §3。

### 2.4.1 算子 vs Model 薄封装：代码里其实是两层，别搞混

读代码时容易以为 embed / lm_head [住在 TransformerModel 里面]，像 struct 的成员函数一样。其实不是。它们和 `linear.cu`、`rms_norm.cu` 一样，先是 **`src/cuda/` 下的通用算子**；`transformer_model_*_forward` 只是在上面套了一层 [很薄的壳]，帮你把 Model 里的权重指针、tied 配置、load 状态接好。真正做乘加、查表的是 cuda 那一层。

可以想成三道工序，各干各的事：

~~~
谁                    在哪                          干什么（人话）
──────────────────────────────────────────────────────────────────────────────
cuda 算子             embed.cu / lm_head.cu         只认指针和 shape：给你 d_embed、
                                                    token_ids，我帮你 gather 出 hidden；
                                                    给你 d_hidden、权重，我帮你 GEMM
                                                    出 logits。不关心这些权重是谁
                                                    的、load 过没有。

Model 薄封装         transformer_model.h           认识 TransformerModel 这个对象：
                                                    从 model 里取出 d_embed / d_lm_head；
                                                    没 load 权重就报错；tied 时走
                                                    tied_lm_head_*，untied 时走
                                                    untied_lm_head_*。Engine 调这一层
                                                    最省事，不用自己拼。

Engine（规划）        inference_engine.*            管 session：这一步 prefill 还是
                                                    decode、跑几层 block、什么时候
                                                    final_norm、要不要 lm_head。权重
                                                    一律只读引用 Model，不自己 alloc
                                                    第二份 embed。
~~~

**权重在谁手里？**

`d_embed`、`d_lm_head`、各层 `LayerWeights[i]`、`d_w_final_norm` 全是 **Model 在 create + load 时** 搞定的，load 完就冻结。Engine 用时只拿指针，**不会** 再 copy 一份权重，也 **不会** 在 destroy Engine 时 free 掉 Model。

**那跟 layer 里的 Linear 有什么不一样？**

Phase 1 的 layer 链有个历史习惯：调用 `transformer_layer_linears_forward_device` 时，**9 个 `d_w_*` 都要调用方显式传进来**。所以 Model 用 `get_layer_weights(i)` 把指针暴露给 Engine，Engine 再传给 layer 链——算子 (`linear_forward_device`) 仍然通用，只是 weight 从 Engine 手里过一手。

embed / lm_head 没有这套 [传 9 个指针] 的历史接口。权重本来就是 Model 级的（见 §2.1），tied 时还要在 forward 里判断 [到底用 d_embed 还是 d_lm_head]。所以在 Model 上直接提供 `transformer_model_embed_forward_device` / `transformer_model_lm_head_forward_device`，把 [取指针 + 检查 + tied 分支] 收进去，Engine 一行调用就行。

对比如下（帮助你对照代码）：

~~~
                    layer 里的 Linear / RMSNorm              embed / lm_head
─────────────────────────────────────────────────────────────────────────────────
权重在哪            LayerWeights[i].d_w_*                    model->d_embed /
                                                             model->d_lm_head
底层算子            linear_forward_device(…, d_w, …)          embed_forward_device(…)
                    调用方必须传 weight                         lm_head_*_forward_device(…)
                                                             调用方传 d_embed / d_lm_head
Model 怎么接        get_layer_weights(i) 暴露指针            transformer_model_*_forward
                    Engine 再传给 Phase 1 layer 链            内部取 model 权重 + tied 判断
~~~

**Engine 能不能跳过 Model 壳，直接调 cuda 算子？**

可以，等价写法大致是：

~~~
embed_forward_device(stream, transformer_model_get_d_embed(model), d_token_ids, …);

// untied：
untied_lm_head_forward_device(stream, handle,
    transformer_model_get_d_lm_head(model), d_hidden, …);

// tied（tie_word_embeddings=1）：
tied_lm_head_forward_device(stream, handle,
    transformer_model_get_d_embed(model), d_hidden, …);
~~~

但要自己保证：权重已 load、tied 时别误用 `get_d_lm_head`（它和 `get_d_embed` 是同一地址，但 GEMM 接口不同）。默认推荐走 Model 薄封装，少踩坑。

**为什么拆成两层，而不是全塞进 Model？**

cuda 算子保持 dumb、好单测：给指针就能跑，不依赖 `TransformerModel` 这个类型。Model 壳表达 [这份 checkpoint 的权重 + tied 配置] 这一层业务边界，Engine 编排 session 时少写重复逻辑。final_norm 已同样处理：`rms_norm_forward_device` + `transformer_model_final_norm_forward_device`。

### 2.5 API 与测试（规划）

- [x] `ModelConfig` POD + 校验（`model_config.h`）
- [x] `transformer_model_create` / `destroy`（骨架：GPU 权重容器 + RopeCosSinCache）
- [x] `TransformerLayerWeights[N]` / `d_embed` / `d_lm_head` / `d_w_final_norm` 分配；tied 可选
- [x] Loader host 权重 H2D 拷贝（内部名 `layer{i}.w_*` / `embed` / `final_norm`）
  - fixture：`load_weights_from_fixture` -> `weight_loader_load_fixture` -> `transformer_model_load_weights`
  - HF Llama safetensors（Python 同名入口）：`load_weights_from_safetensors_hf_llama` 实际走流式 `transformer_model_load_hf_llama_safetensors`，一张表读完立刻 H2D，不再先拼完整 `WeightLoadResult`
- [x] embed / lm_head device 算子（或 gather GEMM）+ `forward_host` 单测
- [x] final norm device（`rms_norm_forward_device` 薄封装）+ `forward_host` 单测
- [x] 2-layer fixture 权重 layout 单测（`tests/test_transformer_model_two_layer_fixture.py`）

---

## 3. 模块 — InferenceEngine

**职责**：**session 边界**；prefill/decode 调度；多 layer forward 编排；维护 KV 与 `cache_len` / `d_pos`。

**规划路径**：`src/engine/inference_engine.{h,cpp}`

### 3.1 资源

~~~
InferenceEngine
  ├── TransformerModel*      只读引用
  ├── KVCache(num_layers=N)
  ├── BufferPool             FA staging；session：d_token_ids / d_logits / d_hidden_out / d_out_token
                             （create 按 max_seq 一次分配，prefill/decode 复用）
                             layer workspace 按 T 分桶；create 预热 T=1
  ├── cudaStream / cublasHandle
  └── SessionState           cache_len；next_pos

每步 ephemeral:
  InferenceForwardCtx        num_tokens, d_token_ids|d_hidden, d_pos, …
~~~

### 3.2 生命周期

~~~
操作                  行为
──────────────────────────────────────────────────────────────────
engine_create(model)  KVCache(N)、pool、stream；cache_len=0；预热 T=1 workspace
engine_reset          kv_cache_reset；cache_len=0；不动 Model / pool
engine_destroy        释放 KV、pool、stream；不 destroy model
forward 每步          栈上 InferenceForwardCtx
~~~

**骨架（已实现）**：`src/engine/inference_engine.{h,cpp}` — `ie_create` /
`destroy` / `reset`；`KVCache(num_layers)` + FA staging BufferPool + `SessionState.next_pos`；
Python `inference_engine_me`；`tests/test_inference_engine.py`。

### 3.3 单步 forward（模块内核心数据流）

~~~
ie_forward_device(engine, &ctx)
  embed（Model）或跳过（测试传 hidden）
  for layer = 0..N-1:
      transformer_layer_linears_forward_device(
          model->layer[layer], kv_cache, layer_idx, …)
      // 每层 append KV；此处不 advance_len
  kv_cache_advance_len(T)          // 全 layer 完成后一次
  final_norm（Model）
  lm_head（Model，可选）
~~~

prefill：`T>1`，`pos=[0..T-1]`。decode：`T=1`，`pos=[cache_len]`，`num_kv_tokens=L+1`。

**forward（已实现）**：`ie_forward_device` / `forward_hidden_host`；数据流见 §3.3；
`tests/test_inference_engine_forward.py`（N=1/N=2 prefill、prefill+decode+reset）。

### 3.4 从 Phase 1 泛化（Engine 内细节）

- [x] `kv_cache_create(..., num_layers=N)`；append/cast 按 `layer_idx`
- [x] per-layer 权重指针；`layer_idx` 传入 layer 链
- [x] 超出 `max_seq` → 报错

### 3.5 API 与测试（规划）

- [x] C：`ie_create` / `destroy` / `reset` / `forward_device` / `forward_hidden_host`
- [x] C：`ie_forward_token_last_logits`（host token -> pool H2D + device forward；末列留在 GPU）
- [x] C：`ie_forward_token_sample`（last_logits + 末列采样 + D2H token id；GenerateLoop 每步调这个）
- [x] C：`ie_forward_token_host`（H2D/D2H 测试包装，内部调 forward_token_device）
- [x] Python：`inference_engine_me` — create/destroy/reset/kv_cache_len/forward_hidden_host/forward_token_host
- [x] `../guide/inference_engine_device_api.md`
- [x] 2-layer prefill e2e；N=1 退化 Phase 1；prefill+decode+reset

---

## 4. 模块 — Sampler / GenerateLoop

**职责**：Engine 产出 logits 之后，**token 出环**；不持有 KV / 权重。

**路径**：`src/engine/generate_loop.{h,cpp}` + Python `generate_loop_me`

### 4.1 边界

GenerateLoop **借用** `InferenceEngine*`；不 create/destroy Engine、不 own KV/权重。

### 4.2 骨架（已实现）

- C：`sampler_top_k_device` / `sampler_top_k_host`（`src/cuda/sampler_top_k.*`）
- C：`generate_loop_run` — prefill + decode；GPU 末列 logits 上 top-k 采样
- Python：`generate_loop_me.generate(engine, prompt_ids, max_new_tokens, eos_token_id=-1)`
- 测试：`tests/test_generate_loop.py`

### 4.3 细节

**Sampler / 文档**

- [x] 末 token logits slice（Engine `forward_token_sample` 内切末列）
- [x] greedy（`top_k==1` via `sampler_top_k_device`）
- [x] temperature（`sampler_top_k_device` 的 `temperature` 参数 + `generate` 透传）
- [x] top-k（`sampler_top_k_host` + `generate` 的 `top_k`/`seed`）
- [x] top-p（`sampler_top_p_host` + `generate` 的 `top_p`/`temperature`/`top_k`）
- [x] 短序列 generate e2e + EOS（`tests/test_generate_loop.py`）
- [x] `doc/guide/generate_loop_device_api.md`

**说明**：temperature / top-k / top-p 的函数签名与组合规则见 API doc [Sampler API] 节。

### 4.4 生产化（骨架后，roadmap 模块 4 / §2.6）

骨架期 `forward_token_step` 每步 cudaMalloc。BufferPool + last_logits + GenerateLoop 只留循环已做完。

~~~
create_engine 一次（按 cfg.max_seq_len / vocab / hidden）
  pool.d_token_ids    int[max_seq]
  pool.d_logits       float[vocab, max_seq]  col-major
  pool.d_hidden_out   float[hidden, max_seq]
  pool.d_out_token    int[1]

每步 sample(host token_ids, T, pos, 采样超参) -> host 上 1 个 token id
  内部：last_logits（H2D + forward）+ 末列采样 + D2H 1 个 int
  GenerateLoop 只调这一步，不碰 stream / memcpy / sampler kernel

例：prompt T=3 再 decode 三次 T=1。create 预热 T=1 layer workspace + d_pos[1]；
    decode 三次只见 H2D 1 个 int + forward + 采样。prefill T=3 仍可能第一次懒分配。
~~~

尺寸核对（TinyLlama 2 层切片，max_seq=256）：logits 约 32MB，hidden 约 2MB。Orin 全局显存约 3.8GB，create 时一次分完可接受。

- [x] GenerateLoop：仅循环 + stop；每步调 `ie_forward_token_sample`
- [ ] Sampler 并行：TODO(perf-topk) / TODO(perf-topp)（greedy / top-k / top-p **功能**已勾；单线程 kernel 是性能债，见 **opt-roadmap.mdc** B 节）

代码：`ie_forward_token_sample`（内部 `last_logits`）；pool 在 `ie_create`。

---

## 5. 模块 — Tokenizer / Detokenizer（引擎外）

**职责**：文本 <-> `token_ids`；**不**持有 Engine / KV / 权重，**不**进 C++。

**正式入口**：`py/hf_tokenizer.py`（`import hf_tokenizer`）。契约见 [`../guide/tokenizer_api.md`](../guide/tokenizer_api.md)。
`python/` 只放 binding `.so`（gitignore）；引擎外纯 Python 放 `py/`。

~~~
切面        内容
──────────────────────────────────────────────────────────────────
输入        文本 prompt；或已有 token_ids（decode）
输出        token_ids / 文本；generate_text 只返回新生成文本
生命周期    无 GPU 对象；词表文件只读；依赖 transformers（CPU）
边界        Engine 仍是 ids 进、ids 出；本模块夹在 GenerateLoop 两侧
~~~

**骨架（已实现）**

- [x] 接 TinyLlama HF 词表（不自研 BPE）
- [x] `encode` / `decode` / `eos_token_id` / `bos_token_id`
- [x] `generate_text`：encode -> `generate_loop_me.generate` -> decode
- [x] e2e：`tests/test_text_generate_e2e.py`

**不做**：C++ Tokenizer；streaming 逐 token 吐字；改 `ie_*` 签名。Chat template 可选。

---

## 6. 模块 — 量化显存（整模进 Orin）

**目标**：22 层 TinyLlama 权重进 ~3.78GB Orin。先 FP16，不够再 INT8/INT4。
**账本**：[`../guide/orin_vram_budget.md`](../guide/orin_vram_budget.md)。

~~~
F32 权重 ~4.4 GB  进不去
FP16     ~2.2 GB  先试（HF 磁盘常为 BF16，加载转 FP16）
INT4     ~0.55 GB 仅当 FP16 整模仍 OOM
~~~

**顺序**：显存探针 -> 图纸 dtype -> FP16 路径（保留 F32 回归）-> 22 层试跑 -> 必要时再量化。
清单见 **roadmap-phase2.mdc** 模块 6。

### 6.0 Phase A 范围锁

只改**权重** dtype。`hidden` / `logits` / KV / BufferPool 仍 F32。
不改 `kv_cache`、session 池的元素类型。以后若要 KV FP16，另开一刀，不进 Phase A / B。

两条路径并存：2 层 F32 切片 vs HF logits 继续绿；22 层走 FP16，数值 tol 另开，不共用 `1e-2`。

### 6.1 Loader：磁盘 dtype -> HostTensor（本步已落地）

Loader 仍无 GPU session。`HostTensor.data` 是 `void *`，用 `dtype` 解释。

~~~
磁盘 JSON dtype     HostTensor.dtype     每元素     做法
---------------------------------------------------------------
F32                 WEIGHT_DTYPE_F32     4 B        原样 memcpy
F16                 WEIGHT_DTYPE_F16     2 B        原样 memcpy
BF16                WEIGHT_DTYPE_F16     2 B        BF16 bits -> f32 -> IEEE half
其它（I8 等）        拒绝                 -          load 返回 -1
~~~

例：磁盘一张 `[2,2]` 的 BF16，bits 对应 `{1.0, 2.0, 0.5, -0.25}`。
load 之后 `dtype=F16`，`data` 是 8 字节 half，值仍是这四个数（它们在 half 里也能精确表示）。

- 同一文件可以混装（一张 F32、一张 F16）；按 tensor 各自处理。
- fixture 路径仍只读 `.f32` -> F32（开发回归不动）。
- HF 名映射 / `lm_head` 2D 转置按元素宽度搬字节，不把 F16 升成 F32。

API helper：`weight_dtype_elem_bytes` / `host_tensor_numel` / `host_tensor_nbytes`（`weight_loader.h`）。

22 层整模不要走 `safetensors_read_file` 那种整文件留在 host 的路径。生产入口是 `transformer_model_load_hf_llama_safetensors`，读盘用 `safetensors_stream_file`。callback 怎么传、和 `max_seq_len` 的差别、以及 Orin 上的 NaN / OOM 记录，见 [`../guide/stream_safetensors_load.md`](../guide/stream_safetensors_load.md)。绝对值小于大约 6.1e-5 的 BF16，在 `float_bits_to_fp16_bits` 里存成 0，避免旧 denormal 分支写出 Inf。

### 6.2 Model：GPU 存 FP16 权重（本步）

`weight_dtype` 是 **Model 字段**，**create 时定死**，不进 `ModelConfig`（那 11 项仍是结构超参）。

~~~
transformer_model_create(cfg)                         -> F32（旧路径，默认）
transformer_model_create_with_weight_dtype(cfg, F16)  -> F16
~~~

create 按 `numel * elem_bytes(weight_dtype)` 分配权重槽（embed / 各层 `d_w_*` / final_norm / 非 tied 的 lm_head）。
例：`hidden=2048` 的 `final_norm`，F32 占 8 KiB，F16 占 4 KiB。RoPE cache 仍是算出来的 F32，不是 checkpoint 权重。

load（仍只能成功一次，immutable 不变）cpu 和读到GPU的数据类型要一致：
HostTensor.dtype 是 loader 读到CPU的数据类型，Model.weight_dtype 是我 create 时选定的类型
~~~
HostTensor.dtype    Model.weight_dtype    结果
----------------------------------------------------------
F32                  F32                   H2D，和以前一样
F16                  F16                   H2D，GPU 上就是 half
F16                  F32                   失败（不在 GPU 升成 F32）
F32                  F16                   失败（不在 H2D 降成 F16）
混装 / 缺张           *                     失败
~~~

`d_w_*` / `d_embed` 指针类型先保持 `float *`：它表示 device 地址。F16 时地址上是 IEEE half，不是 `float`。

由于 create_model 发生在读文件之前，并不知道磁盘中权重类型，所以默认是 F32。load 时检查 Loader 读到 CPU 与 create 选定的类型是否相同。
Python：`create_model(..., weight_dtype="f32"|"f16")`，默认 `"f32"`。

### 6.3 算子：F16 权重 + F32 激活（本步）

范围锁：只量化权重。`hidden` / `logits` / QKV 中间 / KV 仍 F32。

F32 入口签名不动（测试 + 2 层切片）。F16 权重另开 `*_f16w`。layer / Model 按 `weight_dtype` 分发。

~~~
算子            权重      写回/输出     做法
----------------------------------------------------------------
Linear          F16       F32 / F32     走 `cublasGemmEx`（A/B 同为 F16，C/累加 F32）。
                                        layout 与 F32 Sgemm 相同。cuBLAS 不接受 F16×F32，
                                        所以只把本步 x 拷进一块 grow-only F16 staging；
                                        engine hidden 仍是 F32，不开 W 的 F32 工作区。
                                        入口签名不动。lm_head 仍是 naive kernel，不在这一刀。
embed           F16       写出 F32      gather 一行 half，__half2float 写入 hidden
lm_head tied    F16 embed F32 / F32     同 Linear（OP_T：embed 行 · hidden）
lm_head untied  F16       F32 / F32     同算术，W 按 row-major [hidden, vocab] 取
RMSNorm         F16 scale F32 / F32     y = x * inv_rms * float(w)
fused add+RMS   F16 scale F32 / F32     同上；layer 生产路径用这条
~~~

例：Linear `in=2 out=2`，W_f16=[[1,2],[3,4]]，x_f32=[1,1] -> y_f32=[3,7]，和 F32 同一道算术，只是 W 从 half 读。

RMSNorm 的 scale 也是 Model 权重，必须吃 F16，否则 F16 模型过不了 Pre-LN。

F32 路径：`linear_forward_device` / `embed_forward_device` / 现有 lm_head / RMSNorm 一字不改。
Phase 1 Runner 永远传 `WEIGHT_DTYPE_F32`。
`ie_create` 和 Model forward 不再拒 F16。

---

## 7. 并行分支（不改四模块对象模型）

- **MoE FFN**：替换 Model 内 layer FFN 路径
- **热路径性能**：当前主推，见 **opt-roadmap.mdc**（E1 F16w GEMM 为下一刀）
- **落地模块 6**：量化显存（上节）；模块 5 Tokenizer 已收口；INT4 已跳过
- **Phase 3（热路径一波之后）**：多请求合批 / continuous batching、Paged KV、可选 Radix；
  细则与 checklist 见 **roadmap-phase3.mdc**（`phase3_batching.md` 待写）。
  **不是**[开多个 Engine]；那是临时硬扛，业界路径是一套调度合批。

---

## 8. 实现顺序（模块骨架 -> 细节）

1. **WeightLoader** — fixture（可并行起步）
2. **TransformerModel** — 容器 + embed/lm_head + fixture H2D 拷贝
3. **InferenceEngine** — session + N-layer forward + prefill/decode
4. **Sampler / GenerateLoop** — 闭合 token 环
5. **WeightLoader** — safetensors（1 只读格式 -> 2 fixture roundtrip -> 3 HF 名映射 -> 4 真模型验证）
6. **落地模块 5**：Tokenizer（文本进出；已收口）
7. **落地模块 6**：显存账 / 探针 -> FP16 整模（已收口；INT4 已跳过）
8. **热路径**：opt-roadmap E0 已勾；下一刀 E1 F16w Linear GEMM
9. **Phase 3**：多请求合批（E 节有明显加速之后）
10. **并行**：MoE、Graph

**API 契约**：[`../guide/inference_engine_device_api.md`](../guide/inference_engine_device_api.md)；文本入口 [`../guide/tokenizer_api.md`](../guide/tokenizer_api.md)；显存账 [`../guide/orin_vram_budget.md`](../guide/orin_vram_budget.md)。
