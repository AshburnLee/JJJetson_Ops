#include "transformer_runner.h"

#include <cmath>
#include <stdio.h>
#include <unordered_map>

#include "cublas_utils.cuh"
#include "cuda_utils.h"
#include "elementwise.h"
#include "fa.h"
#include "fa_dst_unpack.h"
#include "kv_cache.h"
#include "linear.h"
#include "qkv_pack_fp16.h"
#include "rms_norm.h"
#include "rope.h"
#include "swiglu.h"
#include "weight_loader.h"

// 一层里 Q/K/V/O 和 gate/up/down 共 7 次 Linear，都在这里分流，免得写 7 遍 if/else。
// 权重 F16 → 走 f16w kernel；权重 F32 → 走原来的 cuBLAS。hidden 进出都是 F32。
static int layer_linear_dispatch(void *stream, void *cublas_handle, const float *input,
                                 const float *weight, float *output, int in_features,
                                 int out_features, int num_tokens, WeightDtype weight_dtype) {
    if (weight_dtype == WEIGHT_DTYPE_F16) {
        return linear_forward_device_f16w(stream, cublas_handle, input, weight, output, in_features,
                                          out_features, num_tokens);
    }
    if (weight_dtype != WEIGHT_DTYPE_F32) {
        std::fprintf(stderr, "transformer_layer: unsupported weight_dtype=%d\n",
                     static_cast<int>(weight_dtype));
        return -1;
    }
    return linear_forward_device(stream, cublas_handle, input, weight, output, in_features,
                                 out_features, num_tokens);
}

// Attn 前、FFN 前各有一次 fused RMSNorm，也在这里分流（F16 权重的 scale 要走 f16w）。
static int layer_rms_fused_dispatch(void *stream, float *d_input, float *d_residual,
                                    const float *d_weight, int hidden_size, int num_tokens,
                                    float epsilon, WeightDtype weight_dtype) {
    if (weight_dtype == WEIGHT_DTYPE_F16) {
        return rms_norm_fused_add_forward_device_f16w(stream, d_input, d_residual, d_weight,
                                                      hidden_size, num_tokens, epsilon);
    }
    if (weight_dtype != WEIGHT_DTYPE_F32) {
        std::fprintf(stderr, "transformer_layer: unsupported weight_dtype=%d\n",
                     static_cast<int>(weight_dtype));
        return -1;
    }
    return rms_norm_fused_add_forward_device(stream, d_input, d_residual, d_weight, hidden_size,
                                             num_tokens, epsilon);
}

static constexpr float kTransformerRmsNormEps = 1e-6f;

// Transformer 调度器
struct TransformerRunner {
    int hidden_size = 0;
    int intermediate_size = 0;
    int head_dim = 0;
    int num_q_heads = 0;
    int num_kv_heads = 0;
    int q_dim = 0;
    int kv_dim = 0;
    cudaStream_t stream = nullptr;
    bool owns_stream = false;
    cublasHandle_t cublas_handle = nullptr;
    RopeCosSinCache *rope_cache = nullptr;
    KVCache *kv_cache = nullptr;
    int max_seq_len = 0;
    uint16_t *d_k_fa_fp16 = nullptr;
    uint16_t *d_v_fa_fp16 = nullptr;

    float *d_w_q = nullptr;
    float *d_w_k = nullptr;
    float *d_w_v = nullptr;
    float *d_w_o = nullptr;
    float *d_w_gate = nullptr;
    float *d_w_up = nullptr;
    float *d_w_down = nullptr;
    float *d_w_input_layernorm = nullptr;
    float *d_w_post_attention_layernorm = nullptr;
    // buffer 按 shape 复用，num_tokens 直接体现 shape 的不同
    // device buffer 由Runner 管理，按num_tokens 保存、查找，找不到才 cudamalloc
    // 保存的是Device的指针，避免了 每 次forward 前的 cudaMalloc
    std::unordered_map<int, TransformerLayerLinearDeviceBuffers *> buffers_by_tokens;
    std::unordered_map<int, int *> d_pos_by_tokens;
    // pinned host staging，长度 max_seq_len。d_pos 的 H2D 必须从还活着的 host 出发，
    // 不能用函数栈上的 vector：cudaMemcpyAsync 返回时拷贝可能还没结束。
    int *h_pos = nullptr;
};

static size_t transformer_col_major_bytes(int features, int num_tokens) {
    return static_cast<size_t>(features) * num_tokens * sizeof(float);
}

// cudaMalloc
TransformerLayerLinearDeviceBuffers *
transformer_layer_linear_buffers_create(int num_tokens, int hidden_size, int q_dim, int kv_dim,
                                        int intermediate_size, int head_dim, int num_q_heads,
                                        int num_kv_heads) {
    auto *buffers = new TransformerLayerLinearDeviceBuffers{};
    buffers->num_tokens = num_tokens;
    buffers->hidden_size = hidden_size;
    buffers->q_dim = q_dim;
    buffers->kv_dim = kv_dim;
    buffers->intermediate_size = intermediate_size;

    CUDA_CHECK(
        cudaMalloc(&buffers->d_hidden, transformer_col_major_bytes(hidden_size, num_tokens)));
    CUDA_CHECK(cudaMalloc(&buffers->d_q, transformer_col_major_bytes(q_dim, num_tokens)));
    CUDA_CHECK(cudaMalloc(&buffers->d_k, transformer_col_major_bytes(kv_dim, num_tokens)));
    CUDA_CHECK(cudaMalloc(&buffers->d_v, transformer_col_major_bytes(kv_dim, num_tokens)));
    CUDA_CHECK(cudaMalloc(&buffers->d_attn_out, transformer_col_major_bytes(q_dim, num_tokens)));
    CUDA_CHECK(
        cudaMalloc(&buffers->d_hidden_mid, transformer_col_major_bytes(hidden_size, num_tokens)));
    CUDA_CHECK(
        cudaMalloc(&buffers->d_gate, transformer_col_major_bytes(intermediate_size, num_tokens)));
    CUDA_CHECK(
        cudaMalloc(&buffers->d_up, transformer_col_major_bytes(intermediate_size, num_tokens)));
    CUDA_CHECK(cudaMalloc(&buffers->d_ffn_mid,
                          transformer_col_major_bytes(intermediate_size, num_tokens)));
    CUDA_CHECK(
        cudaMalloc(&buffers->d_hidden_out, transformer_col_major_bytes(hidden_size, num_tokens)));
    CUDA_CHECK(
        cudaMalloc(&buffers->d_residual, transformer_col_major_bytes(hidden_size, num_tokens)));

    const size_t q_fp16_bytes =
        static_cast<size_t>(head_dim) * num_tokens * num_q_heads * sizeof(uint16_t);
    CUDA_CHECK(cudaMalloc(&buffers->d_q_fp16, q_fp16_bytes));

    return buffers;
}

void transformer_layer_linear_buffers_destroy(TransformerLayerLinearDeviceBuffers *buffers) {
    if (buffers == nullptr) {
        return;
    }

    cudaFree(buffers->d_hidden);
    cudaFree(buffers->d_q);
    cudaFree(buffers->d_k);
    cudaFree(buffers->d_v);
    cudaFree(buffers->d_attn_out);
    cudaFree(buffers->d_hidden_mid);
    cudaFree(buffers->d_gate);
    cudaFree(buffers->d_up);
    cudaFree(buffers->d_ffn_mid);
    cudaFree(buffers->d_hidden_out);
    cudaFree(buffers->d_residual);
    cudaFree(buffers->d_q_fp16);
    delete buffers;
}

int transformer_layer_copy_hidden_in(void *stream, TransformerLayerLinearDeviceBuffers *buffers,
                                     const float *d_hidden_in, int hidden_size, int num_tokens) {
    if (buffers == nullptr || d_hidden_in == nullptr) {
        return -1;
    }
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    const size_t bytes = transformer_col_major_bytes(hidden_size, num_tokens);
    if (d_hidden_in != buffers->d_hidden) {
        CUDA_CHECK_RETURN(
            cudaMemcpyAsync(buffers->d_hidden, d_hidden_in, bytes, cudaMemcpyDeviceToDevice, s));
    }
    return 0;
}

int transformer_layer_copy_hidden_out(void *stream, float *d_hidden_out,
                                      TransformerLayerLinearDeviceBuffers *buffers, int hidden_size,
                                      int num_tokens) {
    if (buffers == nullptr || d_hidden_out == nullptr) {
        return -1;
    }
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    const size_t bytes = transformer_col_major_bytes(hidden_size, num_tokens);
    if (d_hidden_out != buffers->d_hidden_out) {
        CUDA_CHECK_RETURN(cudaMemcpyAsync(d_hidden_out, buffers->d_hidden_out, bytes,
                                          cudaMemcpyDeviceToDevice, s));
    }
    return 0;
}

static int transformer_runner_copy_input(cudaStream_t stream,
                                         TransformerLayerLinearDeviceBuffers *buffers,
                                         const float *d_hidden_in, int hidden_size,
                                         int num_tokens) {
    return transformer_layer_copy_hidden_in(stream, buffers, d_hidden_in, hidden_size, num_tokens);
}

static int transformer_runner_copy_output(cudaStream_t stream, float *d_hidden_out,
                                          TransformerLayerLinearDeviceBuffers *buffers,
                                          int hidden_size, int num_tokens) {
    return transformer_layer_copy_hidden_out(stream, d_hidden_out, buffers, hidden_size,
                                             num_tokens);
}

// 单层 Pre-LN Transformer block 的生产算子链：一次调用跑完 Attn + FFN，写出层输出 hidden。
//
// Big picture 里它在哪？
//   Runner/Engine forward -> [本函数，每层调一次] -> 外层 advance_len(T)
//   权重由调用方传入（Runner 自带 d_w_* 或 Model get_layer_weights）；本函数不 own KV，只 append。
//   layer_idx 指定 KV 写哪一层；**不** 改 cache_len（append 后仍由外层 kv_cache_advance_len）。
//   对照：这是 Phase 1 block 本体；Engine 用 num_layers 循环调它。
//   图纸：doc/design/phase1_lifecycle.md §3；buffer 状态表见 transformer-runner.mdc
//
// 内部顺序（例：T=1 decode, cache_len=13, layer_idx=0 -> num_kv_tokens=14, d_pos=[13]）：
//   INPUT：buffers->d_hidden = h [H,T]；d_residual 将被 memset
//   step 1) Pre-Attn RMSNorm+fused add -> d_hidden 供 Q/K/V
//   step 2) Q/K/V Linear + RoPE(Q,K)
//   step 3) Q pack fp16；append K/V 到 KV[layer_idx]；cast；FA -> d_attn_out
//   step 4) O Linear -> d_hidden_mid
//   step 5) Pre-FFN RMSNorm+fused add -> gate/up -> SwiGLU -> down
//   OUTPUT：buffers->d_hidden_out = residual + ffn [H,T]
//
// 成功返回 0。失败返回 -1，此时不要 kv_cache_advance_len。
extern "C" int transformer_layer_linears_forward_device(
    void *stream, void *cublas_handle, TransformerLayerLinearDeviceBuffers *buffers,
    const float *d_w_input_layernorm, const float *d_w_post_attention_layernorm, const float *d_w_q,
    const float *d_w_k, const float *d_w_v, const float *d_w_o, const float *d_w_gate,
    const float *d_w_up, const float *d_w_down, const RopeCosSinCache *rope_cache, const int *d_pos,
    KVCache *kv_cache, int layer_idx, uint16_t *d_k_fa_fp16, uint16_t *d_v_fa_fp16, int max_seq_len,
    int head_dim, int num_q_heads, int num_kv_heads, float rms_norm_epsilon,
    WeightDtype weight_dtype) {
    if (buffers == nullptr) {
        std::fprintf(stderr, "transformer_layer: buffers is null\n");
        return -1;
    }
    const int H = buffers->hidden_size;
    const int T = buffers->num_tokens;
    const int Q = buffers->q_dim;
    const int KV = buffers->kv_dim;
    const int I = buffers->intermediate_size;
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    const size_t hidden_bytes = transformer_col_major_bytes(H, T);

    // step 1：Pre-Attn RMSNorm + fused add（d_residual 存 skip）
    // Pre-Attn:
    /*
    调用前:
    d_hidden   = h        (层输入)
    d_residual = 0        (memset，尚无 skip)

    rms_norm_fused_add 内部:
    z = d_hidden + d_residual = h + 0 = h

    调用后（两个 buffer 都被 in-place 覆盖）:
    d_residual = z = h                    ← 存 skip，给后面 Pre-FFN 用
    d_hidden   = RMSNorm(h) * w_input      ← 供 Q/K/V Linear
    */
    // attn：Pre-Attn RMS -> O Linear
    CUDA_CHECK_RETURN(cudaMemsetAsync(buffers->d_residual, 0, hidden_bytes, s));
    if (layer_rms_fused_dispatch(stream, buffers->d_hidden, buffers->d_residual,
                                 d_w_input_layernorm, H, T, rms_norm_epsilon, weight_dtype) != 0) {
        std::fprintf(stderr, "transformer_layer: pre-attn rms_norm_fused_add failed\n");
        return -1;
    }
    // step 2：Q/K/V Linear + RoPE
    if (layer_linear_dispatch(stream, cublas_handle, buffers->d_hidden, d_w_q, buffers->d_q, H, Q,
                              T, weight_dtype) != 0) {
        std::fprintf(stderr, "transformer_layer: q linear failed\n");
        return -1;
    }
    if (layer_linear_dispatch(stream, cublas_handle, buffers->d_hidden, d_w_k, buffers->d_k, H, KV,
                              T, weight_dtype) != 0) {
        std::fprintf(stderr, "transformer_layer: k linear failed\n");
        return -1;
    }
    if (layer_linear_dispatch(stream, cublas_handle, buffers->d_hidden, d_w_v, buffers->d_v, H, KV,
                              T, weight_dtype) != 0) {
        std::fprintf(stderr, "transformer_layer: v linear failed\n");
        return -1;
    }
    // RoPE
    if (rope_cache != nullptr && d_pos != nullptr) {
        // RoPE 仅作用于 Q/K；V 不旋转。layout 与 d_q/d_k 的 [q_dim/kv_dim, T] col-major 兼容
        if (rope_neox_forward_device(stream, rope_cache, buffers->d_q, buffers->d_q, d_pos,
                                     head_dim, num_q_heads, T, 1) != 0) {
            std::fprintf(stderr, "transformer_layer: rope on Q failed\n");
            return -1;
        }
        if (rope_neox_forward_device(stream, rope_cache, buffers->d_k, buffers->d_k, d_pos,
                                     head_dim, num_kv_heads, T, 1) != 0) {
            std::fprintf(stderr, "transformer_layer: rope on K failed\n");
            return -1;
        }
    }

    // step 3：Q fp16 pack + KV append/cast + FA（layer_idx 层；不改 cache_len）
    /*
    调用前: d_q = fp32 flat [q_dim, T]
    调用后: d_q_fp16 = fp16 [head_dim, T, num_q_heads, 1]（本步 FA Q）
    */
    if (qkv_pack_fp16_forward_device(stream, buffers->d_q, buffers->d_q_fp16, head_dim, T,
                                     num_q_heads) != 0) {
        std::fprintf(stderr, "transformer_layer: q pack fp16 failed\n");
        return -1;
    }

    /*
    KV cache append + 读历史 cast + FA Attention（RoPE 后 flat fp32 d_k/d_v）:
    调用前: cache_len = L；d_q_fp16 为本步 Q；d_k/d_v 为本步 [kv_dim, T] fp32
    append 写入 cache [L, L+T)；cast 得到 d_k/v_fa_fp16 [head_dim, L+T, num_kv_heads, 1]
    FA 调用后: d_attn_out = FA layout [head_dim, T, H]；unpack 进 d_q 再 O Linear
    */
    if (kv_cache == nullptr || d_k_fa_fp16 == nullptr || d_v_fa_fp16 == nullptr) {
        std::fprintf(stderr, "transformer_layer: kv_cache and FA fp16 buffers required\n");
        return -1;
    }
    const int cache_len_before = kv_cache_get_len(kv_cache);
    const int num_kv_tokens = cache_len_before + T;
    if (kv_cache_append_device(stream, kv_cache, layer_idx, buffers->d_k, buffers->d_v, T) != 0) {
        std::fprintf(stderr, "transformer_layer: kv_cache_append failed\n");
        return -1;
    }
    const float *d_k_cache = kv_cache_get_k_device_ptr(kv_cache, layer_idx);
    const float *d_v_cache = kv_cache_get_v_device_ptr(kv_cache, layer_idx);
    if (d_k_cache == nullptr || d_v_cache == nullptr) {
        std::fprintf(stderr, "transformer_layer: kv_cache device ptr is null\n");
        return -1;
    }
    if (kv_cache_cast_fp16_forward_device(stream, d_k_cache, d_k_fa_fp16, head_dim, max_seq_len,
                                          num_kv_heads, num_kv_tokens) != 0) {
        std::fprintf(stderr, "transformer_layer: kv_cache K cast fp16 failed\n");
        return -1;
    }
    if (kv_cache_cast_fp16_forward_device(stream, d_v_cache, d_v_fa_fp16, head_dim, max_seq_len,
                                          num_kv_heads, num_kv_tokens) != 0) {
        std::fprintf(stderr, "transformer_layer: kv_cache V cast fp16 failed\n");
        return -1;
    }

    FaDoubleBufferShape fa_shape{};
    fa_shape.head_dim = head_dim;
    fa_shape.num_q_tokens = T;
    fa_shape.num_kv_tokens = num_kv_tokens;
    fa_shape.num_q_heads = num_q_heads;
    fa_shape.num_kv_heads = num_kv_heads;
    fa_shape.causal = 1;
    fa_shape.q_pos_offset = cache_len_before;
    if (fa_double_buffer_validate_shape(&fa_shape) != 0) {
        std::fprintf(stderr, "transformer_layer: fa shape validation failed\n");
        return -1;
    }
    const float fa_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    if (fa_double_buffer_forward_device(stream, &fa_shape, buffers->d_q_fp16, d_k_fa_fp16,
                                        d_v_fa_fp16, buffers->d_attn_out, fa_scale) != 0) {
        std::fprintf(stderr, "transformer_layer: fa_double_buffer failed\n");
        return -1;
    }

    // FA dst 是 [head_dim, T, H]，O Linear 要 [H*head_dim, T]。T=1 碰巧一样；T>1 必须拆。
    // 复用 d_q：RoPE 后的 Q 已经 pack 走了。
    if (fa_dst_unpack_forward_device(stream, buffers->d_attn_out, buffers->d_q, head_dim, T,
                                     num_q_heads) != 0) {
        std::fprintf(stderr, "transformer_layer: fa dst unpack failed\n");
        return -1;
    }

    // step 4：O Linear
    if (layer_linear_dispatch(stream, cublas_handle, buffers->d_q, d_w_o, buffers->d_hidden_mid, Q,
                              H, T, weight_dtype) != 0) {
        std::fprintf(stderr, "transformer_layer: o linear failed\n");
        return -1;
    }

    // step 5：Pre-FFN RMSNorm + SwiGLU FFN
    // Pre-FFN:
    /*
    调用前:
    d_hidden_mid = attn_out   (O Linear 输出)
    d_residual   = h          (Pre-Attn 存下的 skip)

    rms_norm_fused_add 内部:
    z = attn_out + h          ← 等价「Post-Attn residual add」

    调用后:
    d_residual   = z = h + attn_out       ← 更新 skip（40c Post-FFN add 还会用）
    d_hidden_mid = RMSNorm(z) * w_post  ← 供 gate/up Linear
    */
    // ffn：Pre-FFN RMS -> residual add
    if (layer_rms_fused_dispatch(stream, buffers->d_hidden_mid, buffers->d_residual,
                                 d_w_post_attention_layernorm, H, T, rms_norm_epsilon,
                                 weight_dtype) != 0) {
        std::fprintf(stderr, "transformer_layer: pre-ffn rms_norm_fused_add failed\n");
        return -1;
    }

    // FFN
    if (layer_linear_dispatch(stream, cublas_handle, buffers->d_hidden_mid, d_w_gate,
                              buffers->d_gate, H, I, T, weight_dtype) != 0) {
        std::fprintf(stderr, "transformer_layer: gate linear failed\n");
        return -1;
    }
    if (layer_linear_dispatch(stream, cublas_handle, buffers->d_hidden_mid, d_w_up, buffers->d_up,
                              H, I, T, weight_dtype) != 0) {
        std::fprintf(stderr, "transformer_layer: up linear failed\n");
        return -1;
    }

    if (swiglu_silu_mul_launch_device(stream, buffers->d_gate, buffers->d_up, buffers->d_ffn_mid,
                                      I * T) != 0) {
        std::fprintf(stderr, "transformer_layer: swiglu failed\n");
        return -1;
    }

    if (layer_linear_dispatch(stream, cublas_handle, buffers->d_ffn_mid, d_w_down,
                              buffers->d_hidden_out, I, H, T, weight_dtype) != 0) {
        std::fprintf(stderr, "transformer_layer: down linear failed\n");
        return -1;
    }

    // step 6：Post-FFN residual add -> d_hidden_out
    // Post-FFN residual add：层输出 = d_residual + ffn_out
    // 调用前: d_residual = h + attn_out（Pre-FFN fused add 写入）, d_hidden_out = ffn_out
    // 调用后: d_hidden_out 覆盖为 d_residual + ffn_out（in-place，d_out = d_b）
    const int n_hidden_elem = H * T;
    if (elementwise_add_forward_device(stream, buffers->d_residual, buffers->d_hidden_out,
                                       buffers->d_hidden_out, n_hidden_elem) != 0) {
        std::fprintf(stderr, "transformer_layer: post-ffn elementwise_add failed\n");
        return -1;
    }
    return 0;
}

// Weight 在 Runner create时，H2D 一次，存入Runner中
extern "C" TransformerRunner *
transformer_runner_create(int hidden_size, int intermediate_size, int num_q_heads, int num_kv_heads,
                          int head_dim, int max_seq_len, float freq_base, const float *w_q_host,
                          const float *w_k_host, const float *w_v_host, const float *w_o_host,
                          const float *w_gate_host, const float *w_up_host,
                          const float *w_down_host, const float *w_input_layernorm_host,
                          const float *w_post_attention_layernorm_host, void *stream_in) {
    if (hidden_size <= 0 || intermediate_size <= 0 || num_q_heads <= 0 || num_kv_heads <= 0 ||
        head_dim <= 0 || max_seq_len <= 0) {
        std::fprintf(stderr, "transformer_runner_create: invalid shape\n");
        return nullptr;
    }
    if (w_q_host == nullptr || w_k_host == nullptr || w_v_host == nullptr || w_o_host == nullptr ||
        w_gate_host == nullptr || w_up_host == nullptr || w_down_host == nullptr ||
        w_input_layernorm_host == nullptr || w_post_attention_layernorm_host == nullptr) {
        std::fprintf(stderr, "transformer_runner_create: null weight pointer\n");
        return nullptr;
    }

    const int q_dim = num_q_heads * head_dim;
    const int kv_dim = num_kv_heads * head_dim;

    auto *runner = new TransformerRunner{};
    runner->hidden_size = hidden_size;
    runner->intermediate_size = intermediate_size;
    runner->head_dim = head_dim;
    runner->num_q_heads = num_q_heads;
    runner->num_kv_heads = num_kv_heads;
    runner->q_dim = q_dim;
    runner->kv_dim = kv_dim;
    runner->max_seq_len = max_seq_len;
    runner->owns_stream = (stream_in == nullptr);
    runner->stream = runner->owns_stream ? nullptr : static_cast<cudaStream_t>(stream_in);
    if (runner->owns_stream) {
        CUDA_CHECK(cudaStreamCreateWithFlags(&runner->stream, cudaStreamNonBlocking));
    }

    CUBLAS_CHECK(cublasCreate(&runner->cublas_handle));

    // model 级 RoPE cos/sin cache，create 时 H2D 一次，forward 时查表
    runner->rope_cache = rope_cossin_cache_create(max_seq_len, head_dim, freq_base);
    if (runner->rope_cache == nullptr) {
        transformer_runner_destroy(runner);
        return nullptr;
    }

    runner->kv_cache = kv_cache_create(max_seq_len, head_dim, num_kv_heads, 1);
    if (runner->kv_cache == nullptr) {
        transformer_runner_destroy(runner);
        return nullptr;
    }

    const size_t kv_fa_fp16_bytes =
        static_cast<size_t>(head_dim) * max_seq_len * num_kv_heads * sizeof(uint16_t);
    CUDA_CHECK(cudaMalloc(&runner->d_k_fa_fp16, kv_fa_fp16_bytes));
    CUDA_CHECK(cudaMalloc(&runner->d_v_fa_fp16, kv_fa_fp16_bytes));

    const size_t w_q_bytes = static_cast<size_t>(q_dim) * hidden_size * sizeof(float);
    const size_t w_kv_bytes = static_cast<size_t>(kv_dim) * hidden_size * sizeof(float);
    const size_t w_o_bytes = static_cast<size_t>(hidden_size) * q_dim * sizeof(float);
    const size_t w_gu_bytes = static_cast<size_t>(intermediate_size) * hidden_size * sizeof(float);
    const size_t w_d_bytes = static_cast<size_t>(hidden_size) * intermediate_size * sizeof(float);
    const size_t w_norm_bytes = static_cast<size_t>(hidden_size) * sizeof(float);

    CUDA_CHECK(cudaMalloc(&runner->d_w_q, w_q_bytes));
    CUDA_CHECK(cudaMalloc(&runner->d_w_k, w_kv_bytes));
    CUDA_CHECK(cudaMalloc(&runner->d_w_v, w_kv_bytes));
    CUDA_CHECK(cudaMalloc(&runner->d_w_o, w_o_bytes));
    CUDA_CHECK(cudaMalloc(&runner->d_w_gate, w_gu_bytes));
    CUDA_CHECK(cudaMalloc(&runner->d_w_up, w_gu_bytes));
    CUDA_CHECK(cudaMalloc(&runner->d_w_down, w_d_bytes));
    CUDA_CHECK(cudaMalloc(&runner->d_w_input_layernorm, w_norm_bytes));
    CUDA_CHECK(cudaMalloc(&runner->d_w_post_attention_layernorm, w_norm_bytes));

    CUDA_CHECK(cudaMemcpy(runner->d_w_q, w_q_host, w_q_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(runner->d_w_k, w_k_host, w_kv_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(runner->d_w_v, w_v_host, w_kv_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(runner->d_w_o, w_o_host, w_o_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(runner->d_w_gate, w_gate_host, w_gu_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(runner->d_w_up, w_up_host, w_gu_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(runner->d_w_down, w_down_host, w_d_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(runner->d_w_input_layernorm, w_input_layernorm_host, w_norm_bytes,
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(runner->d_w_post_attention_layernorm, w_post_attention_layernorm_host,
                          w_norm_bytes, cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMallocHost(&runner->h_pos, static_cast<size_t>(max_seq_len) * sizeof(int)));

    return runner;
}

// 负责 cudaFree 释放资源
extern "C" void transformer_runner_destroy(TransformerRunner *runner) {
    if (runner == nullptr) {
        return;
    }

    for (auto &entry : runner->buffers_by_tokens) {
        transformer_layer_linear_buffers_destroy(entry.second);
    }
    runner->buffers_by_tokens.clear();

    for (auto &entry : runner->d_pos_by_tokens) {
        cudaFree(entry.second);
    }
    runner->d_pos_by_tokens.clear();
    if (runner->h_pos != nullptr) {
        CUDA_CHECK(cudaFreeHost(runner->h_pos));
        runner->h_pos = nullptr;
    }

    if (runner->rope_cache != nullptr) {
        rope_cossin_cache_destroy(runner->rope_cache);
        runner->rope_cache = nullptr;
    }

    if (runner->kv_cache != nullptr) {
        kv_cache_destroy(runner->kv_cache);
        runner->kv_cache = nullptr;
    }

    cudaFree(runner->d_k_fa_fp16);
    cudaFree(runner->d_v_fa_fp16);
    runner->d_k_fa_fp16 = nullptr;
    runner->d_v_fa_fp16 = nullptr;

    cudaFree(runner->d_w_q);
    cudaFree(runner->d_w_k);
    cudaFree(runner->d_w_v);
    cudaFree(runner->d_w_o);
    cudaFree(runner->d_w_gate);
    cudaFree(runner->d_w_up);
    cudaFree(runner->d_w_down);
    cudaFree(runner->d_w_input_layernorm);
    cudaFree(runner->d_w_post_attention_layernorm);

    if (runner->cublas_handle != nullptr) {
        CUBLAS_CHECK(cublasDestroy(runner->cublas_handle));
    }
    if (runner->owns_stream && runner->stream != nullptr) {
        CUDA_CHECK(cudaStreamDestroy(runner->stream));
    }

    delete runner;
}

// 按照 num_tokens 的大小 缓存不同的 buffer，避免每次都cudaMalloc
// 只有遇到未见过的 num_tokens 时，才会 cudaMalloc
extern "C" TransformerLayerLinearDeviceBuffers *
transformer_runner_buffers_get(TransformerRunner *runner, int num_tokens) {
    const auto it = runner->buffers_by_tokens.find(num_tokens);
    if (it != runner->buffers_by_tokens.end()) {
        return it->second;
    }

    TransformerLayerLinearDeviceBuffers *buffers = transformer_layer_linear_buffers_create(
        num_tokens, runner->hidden_size, runner->q_dim, runner->kv_dim, runner->intermediate_size,
        runner->head_dim, runner->num_q_heads, runner->num_kv_heads);
    runner->buffers_by_tokens[num_tokens] = buffers;
    return buffers;
}

// 测试路径辅助：为当前 step 准备 device 侧 d_pos。
// - 按 num_tokens 复用已 cudaMalloc 的 buffer (见 d_pos_by_tokens)
// - 每步将 pos[t] 写为 pos_offset + t，再从 session 级 pinned h_pos H2D 到 d_pos
//   prefill:  pos_offset=0        -> [0, 1, ..., T-1]
//   decode:   pos_offset=cache_len -> [cache_len] (num_tokens=1)
// 生产路径 forward_device 由调用方直接提供 ctx->d_pos，不经过此函数。
static int *transformer_runner_d_pos_get(TransformerRunner *runner, int num_tokens, int pos_offset,
                                         cudaStream_t stream) {
    if (num_tokens <= 0 || num_tokens > runner->max_seq_len || runner->h_pos == nullptr) {
        std::fprintf(stderr, "transformer_runner_d_pos_get: invalid num_tokens=%d\n", num_tokens);
        return nullptr;
    }

    // 按 num_tokens 缓存 d_pos buffer；每步根据 pos_offset 刷新 pos[t]=offset+t
    int *d_pos = nullptr;
    const auto it = runner->d_pos_by_tokens.find(num_tokens);
    if (it != runner->d_pos_by_tokens.end()) {
        d_pos = it->second;
    } else {
        CUDA_CHECK(cudaMalloc(&d_pos, static_cast<size_t>(num_tokens) * sizeof(int)));
        runner->d_pos_by_tokens[num_tokens] = d_pos;
    }

    int *h_pos = runner->h_pos;
    for (int t = 0; t < num_tokens; ++t) {
        h_pos[t] = pos_offset + t;
    }
    CUDA_CHECK(cudaMemcpyAsync(d_pos, h_pos, static_cast<size_t>(num_tokens) * sizeof(int),
                               cudaMemcpyHostToDevice, stream));
    return d_pos;
}

// 生产入口：ctx 中 d_hidden_in/out、d_pos 已在 GPU
extern "C" int transformer_runner_forward_device(TransformerRunner *runner,
                                                 const TransformerRunnerForwardCtx *ctx) {
    if (runner == nullptr || ctx == nullptr) {
        return -1;
    }
    if (ctx->d_pos == nullptr) {
        std::fprintf(stderr, "transformer_runner_forward_device: d_pos is null\n");
        return -1;
    }
    // 获取 Device buffer
    TransformerLayerLinearDeviceBuffers *buffers =
        transformer_runner_buffers_get(runner, ctx->num_tokens);
    cudaStream_t stream =
        ctx->stream != nullptr ? static_cast<cudaStream_t>(ctx->stream) : runner->stream;
    // 向 Device buffer D2D
    if (transformer_runner_copy_input(stream, buffers, ctx->d_hidden_in, runner->hidden_size,
                                      ctx->num_tokens) != 0) {
        return -1;
    }

    if (transformer_layer_linears_forward_device(
            stream, runner->cublas_handle, buffers, runner->d_w_input_layernorm,
            runner->d_w_post_attention_layernorm, runner->d_w_q, runner->d_w_k, runner->d_w_v,
            runner->d_w_o, runner->d_w_gate, runner->d_w_up, runner->d_w_down, runner->rope_cache,
            ctx->d_pos, runner->kv_cache, 0, runner->d_k_fa_fp16, runner->d_v_fa_fp16,
            runner->max_seq_len, runner->head_dim, runner->num_q_heads, runner->num_kv_heads,
            kTransformerRmsNormEps, WEIGHT_DTYPE_F32) != 0) {
        std::fprintf(stderr, "transformer_runner_forward_device: layer failed\n");
        return -1;
    }
    if (runner->kv_cache != nullptr &&
        kv_cache_advance_len(runner->kv_cache, ctx->num_tokens) != 0) {
        std::fprintf(stderr, "transformer_runner_forward_device: kv_cache_advance_len failed\n");
        return -1;
    }
    // 计算结束后 D2D
    if (transformer_runner_copy_output(stream, ctx->d_hidden_out, buffers, runner->hidden_size,
                                       ctx->num_tokens) != 0) {
        return -1;
    }
    CUDA_CHECK_RETURN(cudaStreamSynchronize(stream));
    return 0;
}

// Transformer test 入口：host hidden H2D -> layer forward (含 RoPE) -> D2H
extern "C" int transformer_runner_test(TransformerRunner *runner, const float *hidden_in_host,
                                       float *hidden_out_host, int num_tokens, int pos_offset) {
    if (runner == nullptr) {
        return -1;
    }

    // 按照 num_tokens 的大小缓存 buffer，避免每次都 cudaMalloc
    TransformerLayerLinearDeviceBuffers *buffers =
        transformer_runner_buffers_get(runner, num_tokens);
    cudaStream_t stream = runner->stream;
    int *d_pos = transformer_runner_d_pos_get(runner, num_tokens, pos_offset, stream);
    if (d_pos == nullptr) {
        return -1;
    }
    const size_t hidden_bytes = transformer_col_major_bytes(runner->hidden_size, num_tokens);
    // H2D
    CUDA_CHECK_RETURN(cudaMemcpyAsync(buffers->d_hidden, hidden_in_host, hidden_bytes,
                                      cudaMemcpyHostToDevice, stream));
    // Linear + RoPE + Attention 占位 + FFN
    if (transformer_layer_linears_forward_device(
            stream, runner->cublas_handle, buffers, runner->d_w_input_layernorm,
            runner->d_w_post_attention_layernorm, runner->d_w_q, runner->d_w_k, runner->d_w_v,
            runner->d_w_o, runner->d_w_gate, runner->d_w_up, runner->d_w_down, runner->rope_cache,
            d_pos, runner->kv_cache, 0, runner->d_k_fa_fp16, runner->d_v_fa_fp16,
            runner->max_seq_len, runner->head_dim, runner->num_q_heads, runner->num_kv_heads,
            kTransformerRmsNormEps, WEIGHT_DTYPE_F32) != 0) {
        std::fprintf(stderr, "transformer_runner_test: layer failed\n");
        return -1;
    }
    if (runner->kv_cache != nullptr && kv_cache_advance_len(runner->kv_cache, num_tokens) != 0) {
        std::fprintf(stderr, "transformer_runner_test: kv_cache_advance_len failed\n");
        return -1;
    }
    // D2H
    CUDA_CHECK_RETURN(cudaMemcpyAsync(hidden_out_host, buffers->d_hidden_out, hidden_bytes,
                                      cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK_RETURN(cudaStreamSynchronize(stream));
    return 0;
}

extern "C" int transformer_runner_kv_cache_len(const TransformerRunner *runner) {
    if (runner == nullptr || runner->kv_cache == nullptr) {
        return 0;
    }
    return kv_cache_get_len(runner->kv_cache);
}

extern "C" void transformer_runner_kv_cache_reset(TransformerRunner *runner) {
    if (runner == nullptr || runner->kv_cache == nullptr) {
        return;
    }
    kv_cache_reset(runner->kv_cache);
}
