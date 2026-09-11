#pragma once

#include <stddef.h>
#include <stdint.h>

#include "model_config.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum WeightDtype {
    WEIGHT_DTYPE_F32 = 0,
    WEIGHT_DTYPE_F16 = 1,
} WeightDtype;

// 单次 load 产出的 host 权重条目；data/dims/name 由 Loader 分配，result_destroy 释放。
// data 按 dtype 解释：F32 是 float 数组，F16 是 IEEE half 的 2 字节数组（BF16 磁盘值会先转成
// F16）。 例：name=embed, dims=[2,2], dtype=F32, data={1,2,3,4} -> 16 字节；
//     同一张表 dtype=F16 时 data 是 8 字节 half，值仍是这四个数。
typedef struct HostTensor {
    char *name;
    void *data;
    int64_t *dims;
    int ndim;
    WeightDtype dtype;
} HostTensor;

// Loader 输出：ModelConfig + name→tensor 表；无 GPU 对象，调用方 H2D 后交给 Model。
typedef struct WeightLoadResult {
    ModelConfig config;
    HostTensor *tensors;
    int num_tensors;
} WeightLoadResult;

void weight_load_result_init(WeightLoadResult *out);

void weight_load_result_destroy(WeightLoadResult *result);

const HostTensor *weight_load_result_find(const WeightLoadResult *result, const char *name);

// 每元素字节数；未知 dtype 返回 -1。
// 例：WEIGHT_DTYPE_F32 -> 4；WEIGHT_DTYPE_F16 -> 2。
int weight_dtype_elem_bytes(WeightDtype dtype);

// 元素个数；tensor 无效时返回 -1。
// 例：dims=[2,4] -> 8。
int64_t host_tensor_numel(const HostTensor *tensor);

// numel * elem_bytes；无效时返回 0。
// 例：F32 [2,2] -> 16；F16 [2,2] -> 8。
size_t host_tensor_nbytes(const HostTensor *tensor);

// path 是一个目录。打开其中的 config.txt（例如 hidden_size=128），写入 out->config；
// 再按 manifest.txt 逐行找 .f32 文件，每行形如 [embed 2 128 256 weights/embed.f32]，
// 把 float 读进 out->tensors[]（dtype 固定 F32）。目录不对或缺文件则返回 -1。
int weight_loader_load_fixture(const char *path, WeightLoadResult *out);

// path 是一个 .safetensors 文件。读 8 字节头长 + JSON，把每个 tensor 拷到 out->tensors[]
// （名字用 JSON 里的 key，例如 embed、layer0.w_q，不会改成 HF 原名）。
// 磁盘 F32 -> HostTensor F32；磁盘 F16 -> F16；磁盘 BF16 -> host 转成 F16。其它 dtype 失败。
// 同目录 config：优先 config.txt（本引擎 11 项）；没有则试 HF config.json
// （hf_llama_parse_config_json）；都没有则 config 保持全 0。
// safetensors 是真实模型权重的目标格式；当前完成了可读 safetensors + 可验证（步骤 1/2，单测为主）。
// 真实推理场景需从 HF safetensors + config 加载实际权重（步骤 3/4 名映射后接 Model H2D；见 roadmap
// 模块 1）。整模 Phase A 走 F16/BF16，2 层切片回归仍是 F32。
int weight_loader_load_safetensors(const char *path, WeightLoadResult *out);

// load_safetensors + 将 HF 模型中的 weight
// 名映射为该推理引擎中的对应名称（hf_llama_weight_map.cpp）。
int weight_loader_load_safetensors_hf_llama(const char *path, WeightLoadResult *out);

#ifdef __cplusplus
}
#endif
