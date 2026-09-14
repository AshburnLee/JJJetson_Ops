"""用 22 层 TinyLlama F16 整模跑一次文本推理。

把 Tokenizer、Model、Engine、GenerateLoop 串在一起。默认用户句子是：介绍你自己。

在工程根目录、已经 build、conda 环境是 cuda-ops 时：

    PYTHONPATH=python:py python py/run_tinyllama_22layer.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile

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
# 生产 FA 每个 block 最多 16 个 query token。prompt 更长时必须把 prefill 切开。
_FA_MAX_Q_TOKENS = 16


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


def _forward_step(
    engine,
    token_ids: np.ndarray,
    num_tokens: int,
    cache_len: int,
    vocab: int,
) -> np.ndarray:
    logits = np.zeros((vocab, num_tokens), dtype=np.float32, order="F")
    inference_engine_me.forward_token_host(engine, num_tokens, cache_len, token_ids, logits)
    if not np.isfinite(logits).all():
        raise RuntimeError(f"logits not finite after forward T={num_tokens} cache_len={cache_len}")
    return logits


def _generate_chunked_prefill(
    engine,
    prompt_ids: list[int],
    max_new_tokens: int,
    vocab: int,
    eos_id: int,
) -> list[int]:
    """prefill 按 FA 上限切开，decode 每次一个 token。top_k=1 时就是取最后一列 argmax。

    GenerateLoop 会一次把整个 prompt 送给 FA。带对话模板的句子经常超过 16，
    所以这条产品路径用 Engine.forward_token_host 自己串循环，采样规则和
    generate_loop 在 top_k=1 时相同。
    """
    ids = np.array(prompt_ids, dtype=np.int32)
    cache_len = 0
    last_logits = None
    offset = 0
    while offset < ids.size:
        n = min(_FA_MAX_Q_TOKENS, int(ids.size) - offset)
        last_logits = _forward_step(engine, ids[offset : offset + n], n, cache_len, vocab)
        cache_len += n
        offset += n
    if last_logits is None:
        raise RuntimeError("empty prompt")

    new_ids: list[int] = []
    next_id = int(np.argmax(last_logits[:, -1]))
    new_ids.append(next_id)
    if next_id == eos_id:
        return new_ids

    for _ in range(1, max_new_tokens):
        step = np.array([next_id], dtype=np.int32)
        last_logits = _forward_step(engine, step, 1, cache_len, vocab)
        cache_len += 1
        next_id = int(np.argmax(last_logits[:, -1]))
        new_ids.append(next_id)
        if next_id == eos_id:
            break
    return new_ids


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

        model = transformer_model_me.create_model(**cfg, weight_dtype="f16")
        engine = None
        try:
            transformer_model_me.load_weights_from_safetensors_hf_llama(model, st_link)
            vram_probe_me.print_mem("infer_after_load")
            engine = inference_engine_me.create_engine(model)
            vram_probe_me.print_mem("infer_after_ie_create")

            vocab = int(cfg["vocab_size"])
            eos_id = hf_tokenizer.eos_token_id(tokenizer)
            if len(prompt_ids) <= _FA_MAX_Q_TOKENS:
                new_ids = generate_loop_me.generate(
                    engine,
                    np.array(prompt_ids, dtype=np.int32),
                    max_new_tokens,
                    eos_token_id=eos_id,
                    top_k=top_k,
                    seed=seed,
                )
            else:
                if top_k != 1:
                    raise ValueError(
                        "prompt longer than FA max q tokens; this script only "
                        "does greedy (top_k=1) chunked prefill"
                    )
                new_ids = _generate_chunked_prefill(
                    engine, prompt_ids, max_new_tokens, vocab, eos_id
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
