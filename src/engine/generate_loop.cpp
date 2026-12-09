#include "generate_loop.h"

#include <chrono>
#include <stdio.h>

#include "fa.h"
#include "inference_engine.h"
#include "nvtx_range.h"
#include "transformer_model.h"

namespace {

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

void timing_reset(GenerateTiming *opt, int prompt_len) {
    if (opt == nullptr) {
        return;
    }
    opt->prefill_ms = 0.0;
    opt->decode_ms = 0.0;
    opt->decode_steps = 0;
    opt->prompt_len = prompt_len;
    opt->itl_count = 0;
}

void timing_note_itl(GenerateTiming *opt, double step_ms) {
    if (opt == nullptr) {
        return;
    }
    opt->decode_ms += step_ms;
    if (opt->itl_ms != nullptr && opt->itl_count < opt->itl_capacity) {
        opt->itl_ms[opt->itl_count] = step_ms;
        opt->itl_count += 1;
    }
}

} // namespace

// Module 4 GenerateLoop 生产入口：在已有 Engine session 上跑完 [prefill + decode 若干次]，
// 把新生成的 token id 写进 out_token_ids，返回实际生成个数。
//
// Big picture 里它在哪？
//   Loader / Model(权重) / Engine.create 都已经做完；
//   调用方把 InferenceEngine* 借给 [本函数]，本函数只驱动循环和停条件。
//   prefill 中间段调 ie_forward_token_last_logits（只写 KV）；
//   最后一段和 decode 调 ie_forward_token_sample（采样 + D2H 一个 token）。
//   本文件不碰 stream / memcpy / sampler kernel。
//   不 own Engine / KV / 权重，也不 create、destroy、reset session。
//   对照：Engine 的 forward_token_device 是单步；本函数是把单步串成一次 generate。
//   图纸：doc/design/phase2_lifecycle.md §4；doc/guide/generate_loop_device_api.md
//
// 函数内部顺序（例：prompt_ids=[3,17,42]，prompt_len=3，max_new_tokens=6，eos 关闭）：
//   INPUT：cache_len=0，out 空
//   step 0. 校验指针、max_new、采样超参；prompt 与 [prompt+max_new-1] 不得超 max_seq
//   step 1. prefill：把 prompt 按 FA 上限切段写 KV。T=3 时只有一段，sample 一步，
//           cache_len 变成 3，得到 x0。T=24 时先 last_logits 写 [0, 16)，再 sample
//           写 [16, 24)。中间段不采样、不把 logits 搬回 host。
//   step 2. out[0]=x0。若 x0 等于 eos_token_id（且 eos>=0）则到此返回 1
//   step 3. decode 循环 step=1..5：每次 T=1，pos=当前 cache_len，输入是上一步的 token。
//           第 1 次 decode 输入 x0、cache_len=3；得到 x1，cache_len 变成 4；依此类推。
//           采到 eos 就提前停。OUTPUT：out=[x0..x5] 共 6 个 id，cache_len=8
//           （公式：len(prompt)+num_generated-1 = 3+6-1）
//           NVTX：外层 decode 盖住整段循环；每一步再打 decode_step，盖住这一次
//           forward_token_sample（含 embed/N 层/lm_head、采样和 D2H 一个 id）。
//           不再嵌套 forward 色块。max_new=6 时时间线上是 1 条 decode 里嵌 5 条
//           decode_step。
//   step 4. 若 opt 非空，把 prefill_ms / decode_ms / 每步 itl_ms 写进调用方的结构体。
//           decode 步数是 num_generated-1，因为 out[0] 来自 prefill 末尾那一次 sample。
//           旧入口 generate_loop_run 传空指针，循环里不读 clock。
//
// 调用契约：engine 必须已 create 且权重已 load；out_token_ids 由调用方分配，容量 >= max_new。
// eos_token_id<0 表示不启用早停。失败返回 -1；成功返回写入 out 的个数（可能因 EOS 小于 max_new）。
static int generate_loop_run_impl(InferenceEngine *engine, const int *prompt_token_ids,
                                  int prompt_len, int max_new_tokens, int eos_token_id, int top_k,
                                  float temperature, float top_p, uint64_t seed, int *out_token_ids,
                                  int out_capacity, GenerateTiming *opt) {
    // step 0：入参与 session 合法性；后面按 prompt_len + max_new - 1 估最终 cache
    if (engine == nullptr || prompt_token_ids == nullptr || prompt_len <= 0 ||
        max_new_tokens <= 0 || out_token_ids == nullptr || out_capacity < max_new_tokens ||
        top_k <= 0 || temperature <= 0.f || top_p <= 0.f || top_p > 1.f) {
        return -1;
    }
    if (opt != nullptr && opt->itl_capacity < 0) {
        return -1;
    }

    const TransformerModel *model = ie_get_model(engine);
    const ModelConfig *cfg = transformer_model_get_config(model);
    if (cfg == nullptr || transformer_model_is_weights_loaded(model) != 1) {
        return -1;
    }

    const int max_seq_len = cfg->max_seq_len;
    if (prompt_len > max_seq_len) {
        fprintf(stderr, "generate_loop_run: prompt_len exceeds max_seq_len\n");
        return -1;
    }
    if (prompt_len + max_new_tokens - 1 > max_seq_len) {
        fprintf(stderr, "generate_loop_run: would exceed max_seq_len\n");
        return -1;
    }

    timing_reset(opt, prompt_len);
    name_engine_thread();
    NVTX_RANGE("generate");

    int num_generated = 0;
    int next_token = 0;
    // step 1：prefill。FA 一次最多吃 FA_DOUBLE_BUFFER_MAX_Q_TOKENS 个 query。
    // prompt 更长就按段写 KV，例如 24 个 token：先写 [0, 16)，再写 [16, 24)。
    // 中间段只走 last_logits，logits 留在 GPU；最后一段才 sample，回 host 一个 id。
    {
        NVTX_RANGE("prefill");
        Clock::time_point t0;
        if (opt != nullptr) {
            t0 = Clock::now();
        }
        int offset = 0;
        while (offset < prompt_len) {
            int n = prompt_len - offset;
            if (n > FA_DOUBLE_BUFFER_MAX_Q_TOKENS) {
                n = FA_DOUBLE_BUFFER_MAX_Q_TOKENS;
            }
            const int cache_len = ie_kv_cache_len(engine);
            const int last_chunk = (offset + n == prompt_len);
            if (!last_chunk) {
                if (ie_forward_token_last_logits(engine, prompt_token_ids + offset, n, cache_len) !=
                    0) {
                    fprintf(stderr, "generate_loop_run: prefill chunk forward failed\n");
                    return -1;
                }
            } else if (ie_forward_token_sample(engine, prompt_token_ids + offset, n, cache_len,
                                               top_k, temperature, top_p, seed, &next_token) != 0) {
                fprintf(stderr, "generate_loop_run: prefill forward failed\n");
                return -1;
            }
            offset += n;
        }
        if (opt != nullptr) {
            opt->prefill_ms = elapsed_ms(t0);
        }
    }
    // step 2：写入 out[0]；prefill 就碰到 EOS 则不进 decode
    out_token_ids[num_generated++] = next_token;
    if (eos_token_id >= 0 && next_token == eos_token_id) {
        return num_generated;
    }

    int decode_token = next_token;
    // step 3：decode 循环，每次 T=1、pos=cache_len，输入是上一步 token；EOS 提前停
    {
        NVTX_RANGE("decode");
        for (int step = 1; step < max_new_tokens; ++step) {
            // 一步 T=1：forward + sample + D2H。外层 decode 仍盖整段循环。
            NVTX_RANGE("decode_step");
            const int cache_len = ie_kv_cache_len(engine);
            if (cache_len + 1 > max_seq_len) {
                fprintf(stderr, "generate_loop_run: decode exceeds max_seq_len\n");
                return -1;
            }
            Clock::time_point t_step;
            if (opt != nullptr) {
                t_step = Clock::now();
            }
            if (ie_forward_token_sample(engine, &decode_token, 1, cache_len, top_k, temperature,
                                        top_p, seed, &next_token) != 0) {
                fprintf(stderr, "generate_loop_run: decode forward failed\n");
                return -1;
            }
            if (opt != nullptr) {
                timing_note_itl(opt, elapsed_ms(t_step));
            }
            out_token_ids[num_generated++] = next_token;
            decode_token = next_token;
            if (eos_token_id >= 0 && next_token == eos_token_id) {
                break;
            }
        }
    }

    // step 4：可选墙钟。decode 步数不含 prefill 产出的 out[0]。
    if (opt != nullptr) {
        opt->decode_steps = num_generated - 1;
    }
    return num_generated;
}

extern "C" int generate_loop_run(InferenceEngine *engine, const int *prompt_token_ids,
                                 int prompt_len, int max_new_tokens, int eos_token_id, int top_k,
                                 float temperature, float top_p, uint64_t seed, int *out_token_ids,
                                 int out_capacity) {
    return generate_loop_run_impl(engine, prompt_token_ids, prompt_len, max_new_tokens,
                                  eos_token_id, top_k, temperature, top_p, seed, out_token_ids,
                                  out_capacity, nullptr);
}

extern "C" int generate_loop_run_timed(InferenceEngine *engine, const int *prompt_token_ids,
                                       int prompt_len, int max_new_tokens, int eos_token_id,
                                       int top_k, float temperature, float top_p, uint64_t seed,
                                       int *out_token_ids, int out_capacity, GenerateTiming *out) {
    if (out == nullptr) {
        return -1;
    }
    return generate_loop_run_impl(engine, prompt_token_ids, prompt_len, max_new_tokens,
                                  eos_token_id, top_k, temperature, top_p, seed, out_token_ids,
                                  out_capacity, out);
}
