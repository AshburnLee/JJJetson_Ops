# 整模流式 load 和 callback

生产入口是 `transformer_model_load_hf_llama_safetensors`。Python 的 `load_weights_from_safetensors_hf_llama` 调的就是它，不是先 `load_safetensors_hf_llama` 再 `load_weights`。读盘在 `safetensors_stream_file`，每张表怎么用由调用方通过函数指针告诉它。打开 NVTX 时，这一整段是一块 `load_hf_llama_stream`。

这份说明同时记下 22 层 TinyLlama 在 Orin 上踩过的坑。图纸里的 dtype 契约仍看 `phase2_lifecycle.md` §6.1。

---

## 为什么要流式

`create_model(..., weight_dtype="f16")` 会先 `cudaMalloc` 大约 2.1GB 的权重槽。若再用 `safetensors_read_file` 把 2.2GB 整文件留在 host 上，Orin 的统一内存会在 load 中途把进程杀掉。

流式的做法是：循环里只持有当前这一张表，拷上 GPU 之后立刻释放 host。峰值大约是 GPU 权重再加上当前最大的一张表，例如 embed 大约 125MB。

缩短 `max_seq_len` 是另一件事。它只缩小 Engine session 池里的 logits，不改变 22 层权重，也不代替流式 load。验收测试里把它从 2048 改成 256，是因为 2048 时 logits 大约还要 262MiB。

---

## callback 不是对象

`SafetensorsStreamCallback` 是函数指针类型。你交给 `safetensors_stream_file` 的是一个函数的地址，不是一个带着数据的对象。带着 Model 指针的上下文是旁边的 `HfStreamLoadCtx`，通过 `user_data` 传进去。

定义函数的时候只声明形参。真正把实参填进去的地方，是读盘循环里的那一次调用。

~~~
定义（还没有张量）
  hf_stream_load_callback(const HostTensor *hf_tensor, void *user_data)

交出地址（仍然没有张量）
  safetensors_stream_file(path, hf_stream_load_callback, &ctx)

真正调用（这里才填实参）
  callback(&hf_tensor, user_data)
    |
    +-- 整模路径里，callback 指向 hf_stream_load_callback
    +-- user_data 指向 HfStreamLoadCtx
~~~

读完一张、调用返回之后，`safetensors_stream_file` 会立刻释放 `hf_tensor`。所以被调用的函数必须在返回前把需要留下的数据拷到 GPU。

---

## 上机时遇到的问题

**load 被系统杀掉。** 当时 create 已经占住大约 2.1GB，旧路径又把整文件读进 host。改成 `safetensors_stream_file` 之后，同一份 22 层 F16 能够 load 完。证据在 `tests/test_tinyllama_22layer_f16_orin.py`。

**load 成功了，prefill 的 logits 却全是 NaN。** 磁盘上的 BF16 都是正常小数，GPU 上的 `w_q` 却出现了 Inf。用同一套 C++ 转换在 host 上重算，结果和 GPU 一致，所以问题不在 H2D，而在 BF16 转 F16。绝对值小于大约 6.1e-5 的权重，旧 denormal 分支会截错 bit。layer0 里有一项磁盘值是 -2.6e-5，错误结果变成了 -2.0。现在这些数存成 0。转换在 `float_bits_to_fp16_bits`。单测是 `test_load_safetensors_bf16_tiny_flush_to_zero`。

**找不到 GPU 槽时不能假装成功。** 名字已经映射出来，却没有对应的 device 指针，说明文件和 create 时的层数不一致。以前 `hf_stream_load_callback` 会 `return 0`，读盘的人会继续读下一张，未初始化的槽后面一乘就是 NaN。现在改为 `return -1`，整次 load 失败。

**不能只检查是否至少拷了一张表。** 每一层 9 张表，加上 embed 和 final_norm。lm_head 如果没有和 embed 绑在一起，再加一张。TinyLlama 22 层且不 tie 时，总数必须是 201。对不上就失败。

---

## 怎么跑

~~~
./run_tests.sh --suite test_tinyllama_22layer_f16_orin.py

export JJ_HF_LLAMA_SLICE_DIR=/home/junhui/workspace/moe/JJJetson_Ops/models/tinyllama_2layer
./run_tests.sh --suite test_hf_llama_real_slice_smoke.py
./run_tests.sh --suite test_hf_llama_real_slice_logits.py
~~~

2 层切片仍走 F32，用来确认流式入口没有把旧路径打坏。
