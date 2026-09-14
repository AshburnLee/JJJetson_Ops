"""22 层 TinyLlama 用 F16 权重做整模验收：能 load、能短 generate，并且不 OOM。

默认去 models/hf_src/TinyLlama__TinyLlama-1.1B-Chat-v1.0/model.safetensors 读磁盘上的
BF16。Loader 把它转成 host 上的 F16，create_model 用 weight_dtype=f16。

这里有两件彼此独立的事，不要混在一起。第一件是流式 load，它只管把权重搬上 GPU
时的峰值，实现在 C++ 里，本测试只调用入口。第二件是 max_seq_len。HF 的
config.json 里 max_position_embeddings 是 2048，Engine 会按这个长度给 session 池
里的 logits 预留空间，大约 262MiB。本测试在临时目录写 config.txt，把 max_seq_len
改成 256，好让 ie_create 也放得进 Orin。权重仍然是 22 层整模。Loader 会优先读
同目录的 config.txt，所以这个值和 create_model 必须一致。

环境变量 JJ_HF_LLAMA_FULL_DIR 可以改成别的含 model.safetensors 和 config.json 的目录。
没有整模文件时跳过。本测试检查的是不 OOM、logits 有限、KV 长度对，不和 HuggingFace 比数值。
"""

from __future__ import annotations

import json
import os
import tempfile

import generate_loop_me
import inference_engine_me
import numpy as np
import transformer_model_me
import vram_probe_me

from fixture_utils import write_model_config_txt

_NUM_PREFILL = 4
_MAX_NEW = 3
# 这只缩短 session 池，不改变 22 层权重。它和流式 load 不是同一件事。
_MAX_SEQ_LEN = 256
_MIN_FREE_MIB_AFTER_LOAD = 128.0


def _ops_root() -> str:
    return os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _full_model_dir() -> str:
    env = os.environ.get("JJ_HF_LLAMA_FULL_DIR", "").strip()
    if env:
        return env
    return os.path.join(_ops_root(), "models", "hf_src", "TinyLlama__TinyLlama-1.1B-Chat-v1.0")


def _cfg_from_hf_config_json(path: str) -> dict:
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
        "max_seq_len": int(j["max_position_embeddings"]),
        "freq_base": float(j.get("rope_theta", 10000.0)),
        "rms_norm_epsilon": float(j["rms_norm_eps"]),
        "tie_word_embeddings": int(bool(j.get("tie_word_embeddings", False))),
    }


def _skip_reason() -> str | None:
    model_dir = _full_model_dir()
    st_path = os.path.join(model_dir, "model.safetensors")
    cfg_path = os.path.join(model_dir, "config.json")
    if not os.path.isfile(st_path):
        return f"missing {st_path}"
    if not os.path.isfile(cfg_path):
        return f"missing {cfg_path}"
    return None


def _prepare_load_dir(model_dir: str, cfg: dict) -> tuple[str, str, tempfile.TemporaryDirectory]:
    """临时目录：config.txt(max_seq=256) + 指向整模 safetensors 的 symlink。"""
    tmp = tempfile.TemporaryDirectory(prefix="jj_22L_f16_")
    write_model_config_txt(tmp.name, cfg)
    st_src = os.path.join(model_dir, "model.safetensors")
    st_link = os.path.join(tmp.name, "model.safetensors")
    os.symlink(st_src, st_link)
    return tmp.name, st_link, tmp


def test_tinyllama_22layer_f16_load_generate_vram() -> None:
    reason = _skip_reason()
    if reason:
        print(f"Passed test_tinyllama_22layer_f16_load_generate_vram skipped ({reason})")
        return

    model_dir = _full_model_dir()
    cfg = _cfg_from_hf_config_json(os.path.join(model_dir, "config.json"))
    assert cfg["num_layers"] == 22, f"expected 22 layers, got {cfg['num_layers']}"
    cfg["max_seq_len"] = _MAX_SEQ_LEN

    load_dir, st_path, tmp = _prepare_load_dir(model_dir, cfg)
    rep = vram_probe_me.estimate_report(
        hidden_size=cfg["hidden_size"],
        intermediate_size=cfg["intermediate_size"],
        num_layers=cfg["num_layers"],
        num_q_heads=cfg["num_q_heads"],
        num_kv_heads=cfg["num_kv_heads"],
        head_dim=cfg["head_dim"],
        vocab_size=cfg["vocab_size"],
        max_seq=cfg["max_seq_len"],
        tie_word_embeddings=cfg["tie_word_embeddings"],
        weight_dtype="f16",
        kv_dtype="f32",
    )
    print(
        "estimate_22L_f16",
        f"w_mib={rep['weight_mib']:.1f}",
        f"kv_mib={rep['kv_mib']:.2f}",
        f"pool_mib={rep['session_pool_mib']:.2f}",
        f"max_seq={cfg['max_seq_len']}",
    )

    vram_probe_me.print_mem("22L_before_create")
    model = transformer_model_me.create_model(**cfg, weight_dtype="f16")
    engine = None
    try:
        assert transformer_model_me.get_weight_dtype(model) == "f16"
        vram_probe_me.print_mem("22L_after_create_empty")

        transformer_model_me.load_weights_from_safetensors_hf_llama(model, st_path)
        assert transformer_model_me.is_weights_loaded(model)
        free_after_load, total_b = vram_probe_me.query()
        vram_probe_me.print_mem("22L_after_load_weights")
        if free_after_load / (1024**2) < _MIN_FREE_MIB_AFTER_LOAD:
            raise AssertionError(
                f"free too low after load: {free_after_load / (1024**2):.1f} MiB "
                f"(min {_MIN_FREE_MIB_AFTER_LOAD})"
            )

        engine = inference_engine_me.create_engine(model)
        vram_probe_me.print_mem("22L_after_ie_create")

        vocab = int(cfg["vocab_size"])
        token_ids = np.array([1, 15043, 2, 3], dtype=np.int32)
        logits_p = np.zeros((vocab, _NUM_PREFILL), dtype=np.float32, order="F")
        inference_engine_me.forward_token_host(engine, _NUM_PREFILL, 0, token_ids, logits_p)
        assert inference_engine_me.kv_cache_len(engine) == _NUM_PREFILL
        assert inference_engine_me.kv_cache_num_layers(engine) == 22
        if not np.isfinite(logits_p).all():
            raise AssertionError("prefill logits not finite")
        vram_probe_me.print_mem("22L_after_prefill")

        decode_id = np.array([int(np.argmax(logits_p[:, -1]))], dtype=np.int32)
        logits_d = np.zeros((vocab, 1), dtype=np.float32, order="F")
        inference_engine_me.forward_token_host(engine, 1, _NUM_PREFILL, decode_id, logits_d)
        assert inference_engine_me.kv_cache_len(engine) == _NUM_PREFILL + 1
        if not np.isfinite(logits_d).all():
            raise AssertionError("decode logits not finite")
        vram_probe_me.print_mem("22L_after_decode")

        inference_engine_me.reset_engine(engine)
        new_ids = generate_loop_me.generate(
            engine,
            token_ids,
            _MAX_NEW,
            eos_token_id=2,
            top_k=1,
            seed=0,
        )
        assert len(new_ids) == _MAX_NEW
        assert all(0 <= tid < vocab for tid in new_ids)
        vram_probe_me.print_mem("22L_after_generate")

        free_end, _ = vram_probe_me.query()
        print(
            "Passed test_tinyllama_22layer_f16_load_generate_vram",
            f"load_dir={load_dir}",
            f"prefill_argmax={int(np.argmax(logits_p[:, -1]))}",
            f"decode_argmax={int(np.argmax(logits_d[:, 0]))}",
            f"new_ids={list(new_ids)}",
            f"free_after_load_mib={free_after_load / (1024**2):.1f}",
            f"free_end_mib={free_end / (1024**2):.1f}",
            f"cuda_total_mib={total_b / (1024**2):.1f}",
        )
    finally:
        if engine is not None:
            inference_engine_me.destroy_engine(engine)
        transformer_model_me.destroy_model(model)
        vram_probe_me.print_mem("22L_after_destroy")
        tmp.cleanup()


if __name__ == "__main__":
    test_tinyllama_22layer_f16_load_generate_vram()
