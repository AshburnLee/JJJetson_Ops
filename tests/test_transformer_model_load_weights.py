"""TransformerModel: Loader fixture → H2D load weights."""

import os
import tempfile

import numpy as np
import transformer_model_me

from fixture_utils import (
    internal_tensors_to_hf_llama_layout,
    write_hf_llama_config_json,
    write_safetensors_file,
    write_weight_fixture,
)

HIDDEN_SIZE = 128
INTERMEDIATE_SIZE = 256
NUM_LAYERS = 1
NUM_Q_HEADS = 4
NUM_KV_HEADS = 2
HEAD_DIM = 32
Q_DIM = NUM_Q_HEADS * HEAD_DIM
KV_DIM = NUM_KV_HEADS * HEAD_DIM
VOCAB_SIZE = 32000
MAX_SEQ_LEN = 256
SEED = 24


def _tiny_config() -> dict:
    return {
        "hidden_size": HIDDEN_SIZE,
        "intermediate_size": INTERMEDIATE_SIZE,
        "num_layers": NUM_LAYERS,
        "num_q_heads": NUM_Q_HEADS,
        "num_kv_heads": NUM_KV_HEADS,
        "head_dim": HEAD_DIM,
        "vocab_size": VOCAB_SIZE,
        "max_seq_len": MAX_SEQ_LEN,
        "freq_base": 10000.0,
        "rms_norm_epsilon": 1e-6,
        "tie_word_embeddings": 0,
    }


def _fixture_tensors() -> dict[str, np.ndarray]:
    np.random.seed(SEED)
    return {
        "layer0.w_q": np.random.randn(Q_DIM, HIDDEN_SIZE).astype(np.float32),
        "layer0.w_k": np.random.randn(KV_DIM, HIDDEN_SIZE).astype(np.float32),
        "layer0.w_v": np.random.randn(KV_DIM, HIDDEN_SIZE).astype(np.float32),
        "layer0.w_o": np.random.randn(HIDDEN_SIZE, Q_DIM).astype(np.float32),
        "layer0.w_gate": np.random.randn(INTERMEDIATE_SIZE, HIDDEN_SIZE).astype(np.float32),
        "layer0.w_up": np.random.randn(INTERMEDIATE_SIZE, HIDDEN_SIZE).astype(np.float32),
        "layer0.w_down": np.random.randn(HIDDEN_SIZE, INTERMEDIATE_SIZE).astype(np.float32),
        "layer0.w_input_layernorm": np.random.randn(HIDDEN_SIZE).astype(np.float32),
        "layer0.w_post_attention_layernorm": np.random.randn(HIDDEN_SIZE).astype(np.float32),
        "embed": np.random.randn(VOCAB_SIZE, HIDDEN_SIZE).astype(np.float32),
        "lm_head": np.random.randn(HIDDEN_SIZE, VOCAB_SIZE).astype(np.float32),
        "final_norm": np.random.randn(HIDDEN_SIZE).astype(np.float32),
    }


def test_load_weights_from_fixture():
    tensors = _fixture_tensors()
    fixture_dir = tempfile.mkdtemp(prefix="jj_model_fixture_")
    handle = transformer_model_me.create_model(**_tiny_config())
    try:
        write_weight_fixture(fixture_dir, _tiny_config(), tensors)
        assert not transformer_model_me.is_weights_loaded(handle)
        transformer_model_me.load_weights_from_fixture(handle, fixture_dir)
        assert transformer_model_me.is_weights_loaded(handle)

        got_w_q = transformer_model_me.read_layer_w_q_host(handle, 0, Q_DIM, HIDDEN_SIZE)
        if not np.array_equal(got_w_q, tensors["layer0.w_q"]):
            raise AssertionError("d_w_q mismatch after H2D")
        print("Passed test_load_weights_from_fixture")
    finally:
        transformer_model_me.destroy_model(handle)
        for fname in os.listdir(fixture_dir):
            os.remove(os.path.join(fixture_dir, fname))
        os.rmdir(fixture_dir)


def test_load_weights_immutable():
    tensors = _fixture_tensors()
    fixture_dir = tempfile.mkdtemp(prefix="jj_model_fixture_")
    handle = transformer_model_me.create_model(**_tiny_config())
    try:
        write_weight_fixture(fixture_dir, _tiny_config(), tensors)
        transformer_model_me.load_weights_from_fixture(handle, fixture_dir)
        try:
            transformer_model_me.load_weights_from_fixture(handle, fixture_dir)
        except RuntimeError:
            print("Passed test_load_weights_immutable")
            return
        raise AssertionError("expected RuntimeError on second load")
    finally:
        transformer_model_me.destroy_model(handle)
        for fname in os.listdir(fixture_dir):
            os.remove(os.path.join(fixture_dir, fname))
        os.rmdir(fixture_dir)


# safetensors 步骤 4：HF 风格 safetensors + config.json -> Model H2D，与内部 tensor 一致。
def test_load_weights_from_safetensors_hf_llama():
    tensors = _fixture_tensors()
    cfg = _tiny_config()
    tmp_dir = tempfile.mkdtemp(prefix="jj_model_st_hf_")
    st_path = os.path.join(tmp_dir, "model.safetensors")
    handle = transformer_model_me.create_model(**cfg)
    try:
        write_safetensors_file(st_path, internal_tensors_to_hf_llama_layout(tensors))
        write_hf_llama_config_json(os.path.join(tmp_dir, "config.json"), cfg)
        assert not transformer_model_me.is_weights_loaded(handle)
        transformer_model_me.load_weights_from_safetensors_hf_llama(handle, st_path)
        assert transformer_model_me.is_weights_loaded(handle)

        got_w_q = transformer_model_me.read_layer_w_q_host(handle, 0, Q_DIM, HIDDEN_SIZE)
        if not np.array_equal(got_w_q, tensors["layer0.w_q"]):
            raise AssertionError("d_w_q mismatch after safetensors H2D")
        print("Passed test_load_weights_from_safetensors_hf_llama")
    finally:
        transformer_model_me.destroy_model(handle)
        for fname in os.listdir(tmp_dir):
            os.remove(os.path.join(tmp_dir, fname))
        os.rmdir(tmp_dir)


def test_load_weights_f16_h2d():
    """create F16 + 磁盘 F16 -> GPU half，D2H 与 host 一致。"""
    tensors_f32 = _fixture_tensors()
    tensors_f16 = {name: arr.astype(np.float16) for name, arr in tensors_f32.items()}
    cfg = _tiny_config()
    tmp_dir = tempfile.mkdtemp(prefix="jj_model_st_f16_")
    st_path = os.path.join(tmp_dir, "model.safetensors")
    handle = transformer_model_me.create_model(**cfg, weight_dtype="f16")
    try:
        write_safetensors_file(
            st_path, internal_tensors_to_hf_llama_layout(tensors_f32), dtype="F16"
        )
        write_hf_llama_config_json(os.path.join(tmp_dir, "config.json"), cfg)
        assert transformer_model_me.get_weight_dtype(handle) == "f16"
        assert not transformer_model_me.is_weights_loaded(handle)
        transformer_model_me.load_weights_from_safetensors_hf_llama(handle, st_path)
        assert transformer_model_me.is_weights_loaded(handle)

        got_w_q = transformer_model_me.read_layer_w_q_host(handle, 0, Q_DIM, HIDDEN_SIZE)
        if got_w_q.dtype != np.float16:
            raise AssertionError(f"F16 H2D dtype mismatch got={got_w_q.dtype}")
        if not np.array_equal(got_w_q, tensors_f16["layer0.w_q"]):
            raise AssertionError("F16 d_w_q mismatch after H2D")
        got_embed = transformer_model_me.read_global_weight_host(
            handle, "embed", [VOCAB_SIZE, HIDDEN_SIZE]
        )
        if not np.array_equal(got_embed, tensors_f16["embed"]):
            raise AssertionError("F16 embed mismatch after H2D")
        print("Passed test_load_weights_f16_h2d")
    finally:
        transformer_model_me.destroy_model(handle)
        for fname in os.listdir(tmp_dir):
            os.remove(os.path.join(tmp_dir, fname))
        os.rmdir(tmp_dir)


def test_load_weights_rejects_dtype_mismatch():
    """F32 Model 拒 F16 host；F16 Model 拒 F32 fixture。不升不降。"""
    tensors = _fixture_tensors()
    cfg = _tiny_config()
    tmp_dir = tempfile.mkdtemp(prefix="jj_model_dtype_mismatch_")
    st_path = os.path.join(tmp_dir, "model.safetensors")
    f32_handle = transformer_model_me.create_model(**cfg)
    f16_handle = transformer_model_me.create_model(**cfg, weight_dtype="f16")
    fixture_dir = os.path.join(tmp_dir, "fixture")
    try:
        write_safetensors_file(st_path, internal_tensors_to_hf_llama_layout(tensors), dtype="F16")
        write_hf_llama_config_json(os.path.join(tmp_dir, "config.json"), cfg)
        try:
            transformer_model_me.load_weights_from_safetensors_hf_llama(f32_handle, st_path)
        except RuntimeError:
            pass
        else:
            raise AssertionError("expected F32 model to reject F16 host tensors")

        write_weight_fixture(fixture_dir, cfg, tensors)
        try:
            transformer_model_me.load_weights_from_fixture(f16_handle, fixture_dir)
        except RuntimeError:
            print("Passed test_load_weights_rejects_dtype_mismatch")
            return
        raise AssertionError("expected F16 model to reject F32 fixture")
    finally:
        transformer_model_me.destroy_model(f32_handle)
        transformer_model_me.destroy_model(f16_handle)
        for root, dirs, files in os.walk(tmp_dir, topdown=False):
            for fname in files:
                os.remove(os.path.join(root, fname))
            for dname in dirs:
                os.rmdir(os.path.join(root, dname))
        os.rmdir(tmp_dir)


def test_load_weights_f16_immutable_and_no_forward():
    """F16 仍只能 load 一次；现有 F32 embed 路径必须失败。"""
    tensors = _fixture_tensors()
    cfg = _tiny_config()
    tmp_dir = tempfile.mkdtemp(prefix="jj_model_f16_immut_")
    st_path = os.path.join(tmp_dir, "model.safetensors")
    handle = transformer_model_me.create_model(**cfg, weight_dtype="f16")
    try:
        write_safetensors_file(st_path, internal_tensors_to_hf_llama_layout(tensors), dtype="F16")
        write_hf_llama_config_json(os.path.join(tmp_dir, "config.json"), cfg)
        transformer_model_me.load_weights_from_safetensors_hf_llama(handle, st_path)
        try:
            transformer_model_me.load_weights_from_safetensors_hf_llama(handle, st_path)
        except RuntimeError:
            pass
        else:
            raise AssertionError("expected RuntimeError on second F16 load")

        try:
            transformer_model_me.embed_forward_host(handle, np.array([1, 2], dtype=np.int32), 2)
        except RuntimeError:
            print("Passed test_load_weights_f16_immutable_and_no_forward")
            return
        raise AssertionError("expected F16 embed_forward to fail until Linear FP16 lands")
    finally:
        transformer_model_me.destroy_model(handle)
        for fname in os.listdir(tmp_dir):
            os.remove(os.path.join(tmp_dir, fname))
        os.rmdir(tmp_dir)


if __name__ == "__main__":
    test_load_weights_from_fixture()
    test_load_weights_immutable()
    test_load_weights_from_safetensors_hf_llama()
    test_load_weights_f16_h2d()
    test_load_weights_rejects_dtype_mismatch()
    test_load_weights_f16_immutable_and_no_forward()
