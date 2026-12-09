"""infer_metrics：分位公式和三块表，不碰 GPU。"""

from __future__ import annotations

import infer_metrics


def test_nearest_rank_p99_n63_is_max() -> None:
    values = [float(i) for i in range(1, 64)]
    # n=63，P99 下标 ceil(0.99*63)-1=62，也就是 63。
    assert infer_metrics.nearest_rank_percentile(values, 99.0) == 63.0
    assert infer_metrics.nearest_rank_percentile(values, 50.0) == 32.0
    print("Passed test_nearest_rank_p99_n63_is_max")


def test_format_report_has_three_blocks() -> None:
    raw = {
        "prefill_ms": 415.3,
        "decode_ms": 3553.4,
        "decode_steps": 63,
        "prompt_len": 24,
        "itl_ms": [56.41] * 63,
    }
    power = {
        "power_w_mean": None,
        "power_w_max": None,
        "energy_j": None,
        "j_per_token": None,
        "samples": 0,
        "dt_s": 0.5,
        "reason": "本机没有 INA",
    }
    fields = infer_metrics.derive_fields(
        raw,
        load_ms=9575.6,
        vram_used_mib=3404.29,
        vram_free_mib=197.63,
        power=power,
        concurrency=1,
    )
    assert abs(fields["itl_ms_mean"] - (3553.4 / 63.0)) < 1e-9
    text = infer_metrics.format_report(fields)
    assert "======== 1/3 延迟 ========" in text
    assert "======== 2/3 吞吐 ========" in text
    assert "======== 3/3 资源 ========" in text
    assert "itl_ms_mean" in text
    assert "decode_tokens_per_s" in text
    assert "power_w_mean" in text
    assert "n/a" in text
    print("Passed test_format_report_has_three_blocks")


def test_format_repeat_n_less_than_20_hides_p99() -> None:
    ttfts = [400.0, 410.0, 420.0]
    itls = [56.0, 57.0, 58.0]
    text = infer_metrics.format_repeat_report(ttfts, itls)
    assert "======== 1/3 延迟（跨请求）========" in text
    assert "样本少于 20，不报跨请求 P99" in text
    print("Passed test_format_repeat_n_less_than_20_hides_p99")


if __name__ == "__main__":
    test_nearest_rank_p99_n63_is_max()
    test_format_report_has_three_blocks()
    test_format_repeat_n_less_than_20_hides_p99()
