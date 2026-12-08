"""用 22 层 TinyLlama F16 整模跑一次文本推理。

这是生产入口。Tokenizer、Model、Engine 准备好之后，只调用
generate_loop_me.generate。采样在 GPU 上完成，回 host 的只有新 token id。
不要在这里调用 inference_engine_me.forward_token_host。那条路会把整张
logits 拷回 host，只留给需要看整表的单测。

默认用户句子是：介绍你自己。对话模板包完之后 prompt 常常超过 16 个 token。
GenerateLoop 会在 C++ 里按 FA 上限切 prefill：先写 KV 的 [0, 16)，再写
[16, 24)，后面同理。调用方一次交出整段 prompt 即可。

在工程根目录、已经 build、conda 环境是 cuda-ops 时：

    python py/run_tinyllama_22layer.py

跑完会打两行 timing。第一行是 Python 量的 load（create_model 到 create_engine）。
第二行是 C++ GenerateLoop 量的 prefill / decode。decode 的每步毫秒和 tokens/s
只统计 generate 循环里 T=1 的那些步，第一个新 token 算在 prefill 里。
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


def run_once(
    *,
    prompt: str,
    max_new_tokens: int,
    max_seq_len: int,
    top_k: int,
    seed: int,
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

        print(f"prompt={prompt!r}")
        print(f"chat_prompt={chat_prompt!r}")
        print(f"prompt_len={len(prompt_ids)} max_new={max_new_tokens} max_seq={max_seq_len}")
        vram_probe_me.print_mem("infer_before_create")

        # load 墙钟：从建 Model 到 Engine create 返回。Tokenizer / encode 不算进去，
        # 因为那是 CPU 词表，不是 GPU 热路径。prefill / decode 拆不开这一次 generate，
        # 所以打开 JJ_GEN_TIMING，让 generate_loop_run 自己打印那两段。
        t_load0 = time.perf_counter()
        model = transformer_model_me.create_model(**cfg, weight_dtype="f16")
        engine = None
        try:
            transformer_model_me.load_weights_from_safetensors_hf_llama(model, st_link)
            vram_probe_me.print_mem("infer_after_load")
            engine = inference_engine_me.create_engine(model)
            load_ms = (time.perf_counter() - t_load0) * 1000.0
            print(f"timing load_ms={load_ms:.1f}")
            vram_probe_me.print_mem("infer_after_ie_create")

            # 生产步进：GenerateLoop 在 GPU 上采样，回 host 只有新 token id。
            os.environ["JJ_GEN_TIMING"] = "1"
            new_ids = generate_loop_me.generate(
                engine,
                np.array(prompt_ids, dtype=np.int32),
                max_new_tokens,
                eos_token_id=hf_tokenizer.eos_token_id(tokenizer),
                top_k=top_k,
                seed=seed,
            )
            completion = hf_tokenizer.decode(new_ids, tokenizer)
            vram_probe_me.print_mem("infer_after_generate")
            print(f"new_ids={list(new_ids)}")
            print(f"completion={completion}")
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
    args = parser.parse_args(argv)
    run_once(
        prompt=args.prompt,
        max_new_tokens=args.max_new,
        max_seq_len=args.max_seq,
        top_k=args.top_k,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
