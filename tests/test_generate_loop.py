"""GenerateLoop binding: generate_loop_me.generate prefill + decode e2e."""

import os
import tempfile

import generate_loop_me
import inference_engine_me
import numpy as np
import transformer_model_me

from fixture_utils import write_weight_fixture

HIDDEN_SIZE = 128
INTERMEDIATE_SIZE = 256
NUM_Q_HEADS = 4
NUM_KV_HEADS = 2
HEAD_DIM = 32
Q_DIM = NUM_Q_HEADS * HEAD_DIM
KV_DIM = NUM_KV_HEADS * HEAD_DIM
VOCAB_SIZE = 512
MAX_SEQ_LEN = 256
EPS = 1e-6


def _config(num_layers: int = 1) -> dict:
    return {
        "hidden_size": HIDDEN_SIZE,
        "intermediate_size": INTERMEDIATE_SIZE,
        "num_layers": num_layers,
        "num_q_heads": NUM_Q_HEADS,
        "num_kv_heads": NUM_KV_HEADS,
        "head_dim": HEAD_DIM,
        "vocab_size": VOCAB_SIZE,
        "max_seq_len": MAX_SEQ_LEN,
        "freq_base": 10000.0,
        "rms_norm_epsilon": EPS,
        "tie_word_embeddings": 0,
    }


def _fixture_tensors(num_layers: int = 1) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(301)
    tensors: dict[str, np.ndarray] = {}
    for layer_idx in range(num_layers):
        seed = 200 + layer_idx * 50
        r = np.random.default_rng(seed)
        tensors[f"layer{layer_idx}.w_q"] = r.standard_normal((Q_DIM, HIDDEN_SIZE)).astype(
            np.float32
        )
        tensors[f"layer{layer_idx}.w_k"] = r.standard_normal((KV_DIM, HIDDEN_SIZE)).astype(
            np.float32
        )
        tensors[f"layer{layer_idx}.w_v"] = r.standard_normal((KV_DIM, HIDDEN_SIZE)).astype(
            np.float32
        )
        tensors[f"layer{layer_idx}.w_o"] = r.standard_normal((HIDDEN_SIZE, Q_DIM)).astype(
            np.float32
        )
        tensors[f"layer{layer_idx}.w_gate"] = r.standard_normal(
            (INTERMEDIATE_SIZE, HIDDEN_SIZE)
        ).astype(np.float32)
        tensors[f"layer{layer_idx}.w_up"] = r.standard_normal(
            (INTERMEDIATE_SIZE, HIDDEN_SIZE)
        ).astype(np.float32)
        tensors[f"layer{layer_idx}.w_down"] = r.standard_normal(
            (HIDDEN_SIZE, INTERMEDIATE_SIZE)
        ).astype(np.float32)
        tensors[f"layer{layer_idx}.w_input_layernorm"] = r.standard_normal((HIDDEN_SIZE,)).astype(
            np.float32
        )
        tensors[f"layer{layer_idx}.w_post_attention_layernorm"] = r.standard_normal(
            (HIDDEN_SIZE,)
        ).astype(np.float32)
    tensors["embed"] = rng.standard_normal((VOCAB_SIZE, HIDDEN_SIZE)).astype(np.float32)
    tensors["lm_head"] = rng.standard_normal((HIDDEN_SIZE, VOCAB_SIZE)).astype(np.float32)
    tensors["final_norm"] = rng.standard_normal((HIDDEN_SIZE,)).astype(np.float32)
    return tensors


def _setup_engine() -> tuple[int, int, str]:
    cfg = _config(1)
    fixture_dir = tempfile.mkdtemp(prefix="jj_gen_loop_")
    write_weight_fixture(fixture_dir, cfg, _fixture_tensors(1))
    model = transformer_model_me.create_model(**cfg)
    transformer_model_me.load_weights_from_fixture(model, fixture_dir)
    engine = inference_engine_me.create_engine(model)
    return model, engine, fixture_dir


def _cleanup(model: int, engine: int, fixture_dir: str) -> None:
    inference_engine_me.destroy_engine(engine)
    transformer_model_me.destroy_model(model)
    for fname in os.listdir(fixture_dir):
        os.remove(os.path.join(fixture_dir, fname))
    os.rmdir(fixture_dir)


def test_generate_loop_chunked_prefill_over_fa_max() -> None:
    """prompt 长过 FA 一次 launch 上限时，GenerateLoop 应自己切段写 KV。"""
    model, engine, fixture_dir = _setup_engine()
    try:
        prompt_len = 20
        prompt = np.arange(1, prompt_len + 1, dtype=np.int32)
        max_new = 2
        out = generate_loop_me.generate(engine, prompt, max_new, top_k=1, seed=0)
        assert len(out) == max_new
        assert inference_engine_me.kv_cache_len(engine) == prompt_len + max_new - 1
        print("Passed test_generate_loop_chunked_prefill_over_fa_max")
    finally:
        _cleanup(model, engine, fixture_dir)


def test_generate_loop_binding_prefill_decode() -> None:
    model, engine, fixture_dir = _setup_engine()
    try:
        prompt = np.array([3, 17, 42], dtype=np.int32)
        # prefill 产出第 1 个新 token，decode 再跑 5 次，一共 6 个生成 token。
        max_new = 6
        out = generate_loop_me.generate(engine, prompt, max_new)
        assert len(out) == max_new
        assert all(isinstance(t, int) for t in out)
        assert inference_engine_me.kv_cache_len(engine) == len(prompt) + max_new - 1
        print("Passed test_generate_loop_binding_prefill_decode")
    finally:
        _cleanup(model, engine, fixture_dir)


def test_generate_timed_itl_mean_matches_decode_ms() -> None:
    """逐步 ITL 的均值必须等于 decode_ms / decode_steps。"""
    model, engine, fixture_dir = _setup_engine()
    try:
        prompt = np.array([3, 17, 42], dtype=np.int32)
        max_new = 6
        out, raw = generate_loop_me.generate_timed(engine, prompt, max_new)
        assert len(out) == max_new
        assert raw["decode_steps"] == max_new - 1
        assert raw["prompt_len"] == len(prompt)
        itl = list(raw["itl_ms"])
        assert len(itl) == raw["decode_steps"]
        mean = sum(itl) / len(itl)
        from_total = raw["decode_ms"] / float(raw["decode_steps"])
        assert abs(mean - from_total) < 1e-6
        assert raw["prefill_ms"] > 0.0
        assert raw["decode_ms"] > 0.0
        print("Passed test_generate_timed_itl_mean_matches_decode_ms")
    finally:
        _cleanup(model, engine, fixture_dir)


def test_generate_loop_binding_eos_stop() -> None:
    model, engine, fixture_dir = _setup_engine()
    try:
        prompt = np.array([5, 9], dtype=np.int32)
        first = generate_loop_me.generate(engine, prompt, 1)
        eos_id = first[0]

        inference_engine_me.reset_engine(engine)
        out = generate_loop_me.generate(engine, prompt, 10, eos_token_id=eos_id)
        assert len(out) == 1
        assert out[0] == eos_id
        assert inference_engine_me.kv_cache_len(engine) == len(prompt)
        print("Passed test_generate_loop_binding_eos_stop")
    finally:
        _cleanup(model, engine, fixture_dir)


def test_sampler_top_k_host_in_top_set() -> None:
    logits = np.array([0.1, 2.0, 0.5, -1.0, 1.5, 0.0], dtype=np.float32)
    for top_k in (1, 2, 3, len(logits)):
        top_indices = set(np.argsort(logits)[-top_k:].tolist())
        for seed in (0, 42, 99):
            got = generate_loop_me.sampler_top_k_host(logits, top_k, seed)
            assert got in top_indices, f"top_k={top_k} seed={seed} got={got} top={top_indices}"
    print("Passed test_sampler_top_k_host_in_top_set")


def test_sampler_top_k_host_reproducible() -> None:
    logits = np.array([0.1, 2.0, 0.5, -1.0, 1.5, 0.0], dtype=np.float32)
    a = generate_loop_me.sampler_top_k_host(logits, 3, 42)
    b = generate_loop_me.sampler_top_k_host(logits, 3, 42)
    assert a == b
    print("Passed test_sampler_top_k_host_reproducible")


def test_sampler_top_k_one_equals_greedy() -> None:
    logits = np.array([-1.0, 3.0, 2.0, 0.5], dtype=np.float32)
    assert generate_loop_me.sampler_top_k_host(logits, 1, 0) == 1
    print("Passed test_sampler_top_k_one_equals_greedy")


def test_generate_top_k_one_matches_default() -> None:
    model, engine, fixture_dir = _setup_engine()
    try:
        prompt = np.array([3, 17, 42], dtype=np.int32)
        out_default = generate_loop_me.generate(engine, prompt, 3)
        inference_engine_me.reset_engine(engine)
        out_top1 = generate_loop_me.generate(engine, prompt, 3, top_k=1, seed=0)
        assert out_default == out_top1
        print("Passed test_generate_top_k_one_matches_default")
    finally:
        _cleanup(model, engine, fixture_dir)


def test_generate_top_k_reproducible() -> None:
    model, engine, fixture_dir = _setup_engine()
    try:
        prompt = np.array([7, 11, 19], dtype=np.int32)
        out_a = generate_loop_me.generate(engine, prompt, 5, top_k=50, seed=12345)
        inference_engine_me.reset_engine(engine)
        out_b = generate_loop_me.generate(engine, prompt, 5, top_k=50, seed=12345)
        assert out_a == out_b
        assert len(out_a) == 5
        print("Passed test_generate_top_k_reproducible")
    finally:
        _cleanup(model, engine, fixture_dir)


def test_sampler_temperature_default_equals_one() -> None:
    logits = np.array([0.1, 2.0, 0.5, -1.0, 1.5, 0.0], dtype=np.float32)
    a = generate_loop_me.sampler_top_k_host(logits, 3, 42)
    b = generate_loop_me.sampler_top_k_host(logits, 3, 42, temperature=1.0)
    assert a == b
    print("Passed test_sampler_temperature_default_equals_one")


def test_sampler_temperature_greedy_ignores_temperature() -> None:
    logits = np.array([-1.0, 3.0, 2.0, 0.5], dtype=np.float32)
    low_t = generate_loop_me.sampler_top_k_host(logits, 1, 0, temperature=0.5)
    high_t = generate_loop_me.sampler_top_k_host(logits, 1, 0, temperature=2.0)
    assert low_t == high_t == 1
    print("Passed test_sampler_temperature_greedy_ignores_temperature")


def test_sampler_temperature_low_near_argmax() -> None:
    logits = np.array([0.1, 2.0, 0.5, -1.0, 1.5, 0.0], dtype=np.float32)
    got = generate_loop_me.sampler_top_k_host(logits, 3, 42, temperature=0.01)
    assert got == 1
    print("Passed test_sampler_temperature_low_near_argmax")


def test_generate_temperature_reproducible() -> None:
    model, engine, fixture_dir = _setup_engine()
    try:
        prompt = np.array([7, 11, 19], dtype=np.int32)
        out_a = generate_loop_me.generate(engine, prompt, 5, top_k=50, seed=999, temperature=0.8)
        inference_engine_me.reset_engine(engine)
        out_b = generate_loop_me.generate(engine, prompt, 5, top_k=50, seed=999, temperature=0.8)
        assert out_a == out_b
        assert len(out_a) == 5
        print("Passed test_generate_temperature_reproducible")
    finally:
        _cleanup(model, engine, fixture_dir)


def _nucleus_indices(logits: np.ndarray, top_p: float, temperature: float = 1.0) -> set[int]:
    scaled = logits.astype(np.float64) / float(temperature)
    scaled -= np.max(scaled)
    probs = np.exp(scaled)
    probs /= np.sum(probs)
    order = np.argsort(probs)[::-1]
    cum = 0.0
    nucleus: list[int] = []
    for idx in order:
        nucleus.append(int(idx))
        cum += float(probs[idx])
        if cum >= top_p:
            break
    return set(nucleus)


def test_sampler_top_p_host_in_nucleus() -> None:
    logits = np.array([0.1, 2.0, 0.5, -1.0, 1.5, 0.0], dtype=np.float32)
    for top_p in (0.5, 0.9, 1.0):
        allowed = _nucleus_indices(logits, top_p)
        for seed in (0, 42, 99):
            got = generate_loop_me.sampler_top_p_host(logits, top_p, seed)
            assert got in allowed, f"top_p={top_p} seed={seed} got={got} nucleus={allowed}"
    print("Passed test_sampler_top_p_host_in_nucleus")


def test_sampler_top_p_host_reproducible() -> None:
    logits = np.array([0.1, 2.0, 0.5, -1.0, 1.5, 0.0], dtype=np.float32)
    a = generate_loop_me.sampler_top_p_host(logits, 0.9, 42, temperature=0.8)
    b = generate_loop_me.sampler_top_p_host(logits, 0.9, 42, temperature=0.8)
    assert a == b
    print("Passed test_sampler_top_p_host_reproducible")


def test_sampler_top_p_low_near_argmax() -> None:
    logits = np.array([0.1, 2.0, 0.5, -1.0, 1.5, 0.0], dtype=np.float32)
    got = generate_loop_me.sampler_top_p_host(logits, 0.01, 42, temperature=0.01)
    assert got == 1
    print("Passed test_sampler_top_p_low_near_argmax")


def test_generate_top_p_reproducible() -> None:
    model, engine, fixture_dir = _setup_engine()
    try:
        prompt = np.array([7, 11, 19], dtype=np.int32)
        out_a = generate_loop_me.generate(
            engine, prompt, 5, top_k=50, seed=777, temperature=0.9, top_p=0.95
        )
        inference_engine_me.reset_engine(engine)
        out_b = generate_loop_me.generate(
            engine, prompt, 5, top_k=50, seed=777, temperature=0.9, top_p=0.95
        )
        assert out_a == out_b
        assert len(out_a) == 5
        print("Passed test_generate_top_p_reproducible")
    finally:
        _cleanup(model, engine, fixture_dir)


def test_generate_top_p_one_uses_top_k_path() -> None:
    model, engine, fixture_dir = _setup_engine()
    try:
        prompt = np.array([3, 17, 42], dtype=np.int32)
        out_top_k = generate_loop_me.generate(engine, prompt, 3, top_k=50, seed=12345)
        inference_engine_me.reset_engine(engine)
        out_top_p1 = generate_loop_me.generate(engine, prompt, 3, top_k=50, seed=12345, top_p=1.0)
        assert out_top_k == out_top_p1
        print("Passed test_generate_top_p_one_uses_top_k_path")
    finally:
        _cleanup(model, engine, fixture_dir)


if __name__ == "__main__":
    test_generate_loop_chunked_prefill_over_fa_max()
    test_generate_loop_binding_prefill_decode()
    test_generate_timed_itl_mean_matches_decode_ms()
    test_generate_loop_binding_eos_stop()
    test_sampler_top_k_host_in_top_set()
    test_sampler_top_k_host_reproducible()
    test_sampler_top_k_one_equals_greedy()
    test_generate_top_k_one_matches_default()
    test_generate_top_k_reproducible()
    test_sampler_temperature_default_equals_one()
    test_sampler_temperature_greedy_ignores_temperature()
    test_sampler_temperature_low_near_argmax()
    test_generate_temperature_reproducible()
    test_sampler_top_p_host_in_nucleus()
    test_sampler_top_p_host_reproducible()
    test_sampler_top_p_low_near_argmax()
    test_generate_top_p_reproducible()
    test_generate_top_p_one_uses_top_k_path()
