#pragma once

#include <stddef.h>
#include <stdint.h>

typedef struct InferenceEngine InferenceEngine;

#ifdef __cplusplus
extern "C" {
#endif

// Prefill prompt then decode loop. Writes newly generated tokens to out_token_ids.
// eos_token_id < 0 disables EOS early stop. top_k <= 0 or temperature <= 0 is invalid.
// top_k==1 greedy uses top_k path when top_p>=1. top_p<1 uses sampler_top_p_device.
int generate_loop_run(InferenceEngine *engine, const int *prompt_token_ids, int prompt_len,
                      int max_new_tokens, int eos_token_id, int top_k, float temperature,
                      float top_p, uint64_t seed, int *out_token_ids, int out_capacity);

// 记时原料：GenerateLoop 只填写这些字段，不算 P99、不画表。
// itl_ms 由调用方提供；本结构体不 malloc。capacity 为 0 或指针为空时仍填写三段墙钟。
// 例：max_new=64 且没有提前 EOS 时，decode_steps=63，itl_count=63，
//     itl_ms[0] 是第一次 T=1 decode 的毫秒数。
typedef struct GenerateTiming {
    double prefill_ms;
    double decode_ms;
    int decode_steps;
    int prompt_len;
    double *itl_ms;
    int itl_capacity;
    int itl_count;
} GenerateTiming;

// 与 generate_loop_run 相同的循环，另外把墙钟写进 out。out 不能为空。
int generate_loop_run_timed(InferenceEngine *engine, const int *prompt_token_ids, int prompt_len,
                            int max_new_tokens, int eos_token_id, int top_k, float temperature,
                            float top_p, uint64_t seed, int *out_token_ids, int out_capacity,
                            GenerateTiming *out);

#ifdef __cplusplus
}
#endif
