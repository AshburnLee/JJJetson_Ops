"""用 22 层 TinyLlama F16 整模跑一次文本推理。

这是生产入口。Tokenizer、Model、Engine 准备好之后，只调用
generate_loop_me.generate_timed。采样在 GPU 上完成，回 host 的只有新 token id。
不要在这里调用 inference_engine_me.forward_token_host。那条路会把整张
logits 拷回 host，只留给需要看整表的单测。

默认用户句子是：介绍你自己。对话模板包完之后 prompt 常常超过 16 个 token。
GenerateLoop 会在 C++ 里按 FA 上限切 prefill：先写 KV 的 [0, 16)，再写
[16, 24)，后面同理。调用方一次交出整段 prompt 即可。

在工程根目录、已经 build、conda 环境是 cuda-ops 时：

    python py/run_tinyllama_22layer.py

跑完在 completion= 之后打三类表：延迟、吞吐、资源。load 墙钟进资源块。
prefill / decode 和逐步 ITL 由 generate_timed 提供原料，infer_metrics 算字段。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time

import generate_loop_me
import hf_tokenizer
import infer_metrics
import inference_engine_me
import numpy as np
import transformer_model_me
import vram_probe_me

_DEFAULT_MODEL_REL = os.path.join("models", "hf_src", "TinyLlama__TinyLlama-1.1B-Chat-v1.0")
_DEFAULT_PROMPT = "介绍你自己"
_DEFAULT_MAX_SEQ = 256
_DEFAULT_MAX_NEW = 64


def _ops_root() -> str:
    return os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _model_dir() -> str:
    env = os.environ.get("JJ_HF_LLAMA_FULL_DIR", "").strip()
    if env:
        return env
    return os.path.join(_ops_root(), _DEFAULT_MODEL_REL)


def _cfg_from_hf_config_json(path: str, max_seq_len: int) -> dict:
    with open(path, encoding="utf-8") as f:
        j = json.load(f)
    num_q = int(j["num_attention_heads"])
    hidden = int(j["hidden_size"])
    return {
        "hidden_size": hidden,
        "intermediate_size": int(j["intermediate_size"]),
        "num_layers": int(j["num_hidden_layers"]),
        "num_q_heads": num_q,
        "num_kv_heads": int(j.get("num_key_value_heads", num_q)),
        "head_dim": int(j.get("head_dim", hidden // num_q)),
        "vocab_size": int(j["vocab_size"]),
        "max_seq_len": max_seq_len,
        "freq_base": float(j.get("rope_theta", 10000.0)),
        "rms_norm_epsilon": float(j["rms_norm_eps"]),
        "tie_word_embeddings": int(bool(j.get("tie_word_embeddings", False))),
    }


def _write_config_txt(dir_path: str, cfg: dict) -> None:
    os.makedirs(dir_path, exist_ok=True)
    with open(os.path.join(dir_path, "config.txt"), "w", encoding="utf-8") as f:
        for key, value in cfg.items():
            f.write(f"{key}={value}\n")


def _format_chat_prompt(tokenizer, user_text: str) -> str:
    """TinyLlama-Chat 需要对话模板，否则模型不知道现在该轮到助手说话。

    若词表带 apply_chat_template，就用它包一层 user 消息，并补上助手开口标记。
    若没有这个方法，就退回原始用户句子，由 encode 自己加 BOS。
    """
    apply = getattr(tokenizer, "apply_chat_template", None)
    if apply is None:
        return user_text
    messages = [{"role": "user", "content": user_text}]
    return apply(messages, tokenize=False, add_generation_prompt=True)


def _vram_mib() -> tuple[float, float]:
    free_b, total_b = vram_probe_me.query()
    used_mib = (total_b - free_b) / (1024.0 * 1024.0)
    free_mib = free_b / (1024.0 * 1024.0)
    return used_mib, free_mib


def run_once(
    *,
    prompt: str,
    max_new_tokens: int,
    max_seq_len: int,
    top_k: int,
    seed: int,
    repeats: int = 1,
) -> str:
    model_dir = _model_dir()
    st_src = os.path.join(model_dir, "model.safetensors")
    cfg_json = os.path.join(model_dir, "config.json")
    if not os.path.isfile(st_src):
        raise FileNotFoundError(f"missing weights: {st_src}")
    if not os.path.isfile(cfg_json):
        raise FileNotFoundError(f"missing config: {cfg_json}")

    cfg = _cfg_from_hf_config_json(cfg_json, max_seq_len)
    if int(cfg["num_layers"]) != 22:
        raise ValueError(f"expected 22 layers, got {cfg['num_layers']}")

    tokenizer = hf_tokenizer.load_tokenizer(model_dir)
    chat_prompt = _format_chat_prompt(tokenizer, prompt)
    used_template = chat_prompt != prompt
    prompt_ids = hf_tokenizer.encode(
        chat_prompt,
        tokenizer,
        add_special_tokens=not used_template,
    )
    if not prompt_ids:
        raise ValueError("encode produced empty token list")
    if len(prompt_ids) + max_new_tokens > max_seq_len:
        raise ValueError(
            f"prompt_len={len(prompt_ids)} plus max_new={max_new_tokens} "
            f"exceeds max_seq_len={max_seq_len}"
        )

    tmp = tempfile.TemporaryDirectory(prefix="jj_22L_infer_")
    try:
        _write_config_txt(tmp.name, cfg)
        st_link = os.path.join(tmp.name, "model.safetensors")
        os.symlink(st_src, st_link)

        print(f"prompt={prompt!r}", flush=True)
        print(f"chat_prompt={chat_prompt!r}", flush=True)
        print(
            f"prompt_len={len(prompt_ids)} max_new={max_new_tokens} max_seq={max_seq_len}",
            flush=True,
        )
        vram_probe_me.print_mem("infer_before_create")

        # load 墙钟：从建 Model 到 Engine create 返回。Tokenizer / encode 不算进去，
        # 因为那是 CPU 词表，不是 GPU 热路径。prefill / decode 由 generate_timed 填写。
        t_load0 = time.perf_counter()
        model = transformer_model_me.create_model(**cfg, weight_dtype="f16")
        engine = None
        completion = ""
        try:
            transformer_model_me.load_weights_from_safetensors_hf_llama(model, st_link)
            vram_probe_me.print_mem("infer_after_load")
            engine = inference_engine_me.create_engine(model)
            load_ms = (time.perf_counter() - t_load0) * 1000.0
            vram_probe_me.print_mem("infer_after_ie_create")

            prompt_arr = np.array(prompt_ids, dtype=np.int32)
            eos_id = hf_tokenizer.eos_token_id(tokenizer)
            n_rep = max(1, int(repeats))
            ttfts: list[float] = []
            itl_means: list[float] = []
            for rep in range(n_rep):
                if rep > 0:
                    inference_engine_me.reset_engine(engine)
                sampler = infer_metrics.PowerSampler(dt_s=0.5)
                sampler.start()
                new_ids, raw = generate_loop_me.generate_timed(
                    engine,
                    prompt_arr,
                    max_new_tokens,
                    eos_token_id=eos_id,
                    top_k=top_k,
                    seed=seed,
                )
                sampler.stop()
                used_mib, free_mib = _vram_mib()
                power = sampler.summary(num_generated=len(new_ids))
                fields = infer_metrics.derive_fields(
                    raw,
                    load_ms=load_ms,
                    vram_used_mib=used_mib,
                    vram_free_mib=free_mib,
                    power=power,
                    concurrency=1,
                )
                if fields["ttft_ms"] is not None:
                    ttfts.append(float(fields["ttft_ms"]))
                if fields["itl_ms_mean"] is not None:
                    itl_means.append(float(fields["itl_ms_mean"]))
                completion = hf_tokenizer.decode(new_ids, tokenizer)
                vram_probe_me.print_mem("infer_after_generate")
                print(f"new_ids={list(new_ids)}", flush=True)
                print(f"completion={completion}", flush=True)
                print(infer_metrics.format_report(fields), flush=True)
            if n_rep > 1:
                print(infer_metrics.format_repeat_report(ttfts, itl_means), flush=True)
            return completion
        finally:
            if engine is not None:
                inference_engine_me.destroy_engine(engine)
            transformer_model_me.destroy_model(model)
            vram_probe_me.print_mem("infer_after_destroy")
    finally:
        tmp.cleanup()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="22-layer TinyLlama F16 text inference")
    parser.add_argument("--prompt", default=_DEFAULT_PROMPT)
    parser.add_argument("--max-new", type=int, default=_DEFAULT_MAX_NEW)
    parser.add_argument("--max-seq", type=int, default=_DEFAULT_MAX_SEQ)
    parser.add_argument("--top-k", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=1, help="同一份权重上重复 generate 的次数")
    args = parser.parse_args(argv)
    run_once(
        prompt=args.prompt,
        max_new_tokens=args.max_new,
        max_seq_len=args.max_seq,
        top_k=args.top_k,
        seed=args.seed,
        repeats=args.repeats,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
