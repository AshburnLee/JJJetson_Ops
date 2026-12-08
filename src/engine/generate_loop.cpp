#include "generate_loop.h"

#include <chrono>
#include <cstdlib>
#include <stdio.h>

#include "fa.h"
#include "inference_engine.h"
#include "nvtx_range.h"
#include "transformer_model.h"

// 产品脚本要拆 load / prefill / decode 三段墙钟。prefill 和 decode 的边界只在本函数里，
// 所以在这里用 monotonic clock 包住现有的两段；load 仍由 Python 的 run_once 自己量。
// 采样路径每次都会 D2H 一个 token，因此这段 CPU 墙钟已经把对应 GPU 活等完了。
//
// 环境变量 JJ_GEN_TIMING 非空且不是 "0" 时才打印，避免单测每次 generate 都多一行。
// 产品脚本 run_tinyllama_22layer.py 会在调用 generate 之前打开它。
//
// 例：prefill 1200.0 ms，decode 循环 63 步共 6300.0 ms（max_new=64，第一个新 token 算在 prefill）。
//   INPUT：prefill_ms=1200.0，decode_ms=6300.0，decode_steps=63
//   OUTPUT：decode_ms_per_token=100.00，decode_tokens_per_s=10.00
//   公式：每步毫秒 = decode_ms / decode_steps；吞吐 = decode_steps / (decode_ms / 1000)
static void maybe_print_generate_timing(double prefill_ms, double decode_ms, int decode_steps) {
    const char *flag = std::getenv("JJ_GEN_TIMING");
    if (flag == nullptr || flag[0] == '\0' || flag[0] == '0') {
        return;
    }
    if (decode_steps > 0 && decode_ms > 0.0) {
        const double ms_per_token = decode_ms / static_cast<double>(decode_steps);
        const double tokens_per_s = static_cast<double>(decode_steps) / (decode_ms / 1000.0);
        fprintf(stdout,
                "timing prefill_ms=%.1f decode_ms=%.1f decode_steps=%d "
                "decode_ms_per_token=%.2f decode_tokens_per_s=%.2f\n",
                prefill_ms, decode_ms, decode_steps, ms_per_token, tokens_per_s);
    } else {
        fprintf(stdout, "timing prefill_ms=%.1f decode_ms=%.1f decode_steps=%d\n", prefill_ms,
                decode_ms, decode_steps);
    }
    fflush(stdout);
}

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
//   step 4. 若 JJ_GEN_TIMING 已打开，则打印 prefill / decode 墙钟。decode 步数是
//           num_generated-1，因为 out[0] 来自 prefill 末尾那一次 sample。
//
// 调用契约：engine 必须已 create 且权重已 load；out_token_ids 由调用方分配，容量 >= max_new。
// eos_token_id<0 表示不启用早停。失败返回 -1；成功返回写入 out 的个数（可能因 EOS 小于 max_new）。
extern "C" int generate_loop_run(InferenceEngine *engine, const int *prompt_token_ids,
                                 int prompt_len, int max_new_tokens, int eos_token_id, int top_k,
                                 float temperature, float top_p, uint64_t seed, int *out_token_ids,
                                 int out_capacity) {
    // step 0：入参与 session 合法性；后面按 prompt_len + max_new - 1 估最终 cache
    if (engine == nullptr || prompt_token_ids == nullptr || prompt_len <= 0 ||
        max_new_tokens <= 0 || out_token_ids == nullptr || out_capacity < max_new_tokens ||
        top_k <= 0 || temperature <= 0.f || top_p <= 0.f || top_p > 1.f) {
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

    name_engine_thread();
    NVTX_RANGE("generate");

    int num_generated = 0;
    int next_token = 0;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    using Clock = std::chrono::steady_clock;
    // step 1：prefill。FA 一次最多吃 FA_DOUBLE_BUFFER_MAX_Q_TOKENS 个 query。
    // prompt 更长就按段写 KV，例如 24 个 token：先写 [0, 16)，再写 [16, 24)。
    // 中间段只走 last_logits，logits 留在 GPU；最后一段才 sample，回 host 一个 id。
    {
        NVTX_RANGE("prefill");
        const auto t0 = Clock::now();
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
        prefill_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    }
    // step 2：写入 out[0]；prefill 就碰到 EOS 则不进 decode
    out_token_ids[num_generated++] = next_token;
    if (eos_token_id >= 0 && next_token == eos_token_id) {
        maybe_print_generate_timing(prefill_ms, decode_ms, 0);
        return num_generated;
    }

    int decode_token = next_token;
    // step 3：decode 循环，每次 T=1、pos=cache_len，输入是上一步 token；EOS 提前停
    {
        NVTX_RANGE("decode");
        const auto t0 = Clock::now();
        for (int step = 1; step < max_new_tokens; ++step) {
            // 一步 T=1：forward + sample + D2H。外层 decode 仍盖整段循环。
            NVTX_RANGE("decode_step");
            const int cache_len = ie_kv_cache_len(engine);
            if (cache_len + 1 > max_seq_len) {
                fprintf(stderr, "generate_loop_run: decode exceeds max_seq_len\n");
                return -1;
            }
            if (ie_forward_token_sample(engine, &decode_token, 1, cache_len, top_k, temperature,
                                        top_p, seed, &next_token) != 0) {
                fprintf(stderr, "generate_loop_run: decode forward failed\n");
                return -1;
            }
            out_token_ids[num_generated++] = next_token;
            decode_token = next_token;
            if (eos_token_id >= 0 && next_token == eos_token_id) {
                break;
            }
        }
        decode_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    }

    // step 4：可选墙钟。decode 步数不含 prefill 产出的 out[0]。
    maybe_print_generate_timing(prefill_ms, decode_ms, num_generated - 1);
    return num_generated;
}
