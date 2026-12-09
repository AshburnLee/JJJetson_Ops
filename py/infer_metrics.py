"""产品脚本的指标模块：分位、吞吐公式、功耗采样、三块表。

不碰 Engine / KV / forward。GenerateLoop 只提供 prefill_ms、decode_ms、
decode_steps、prompt_len 和逐步 itl_ms。本模块把这些原料算成文档里的字段，
并在 completion= 之后打出 1/3 延迟、2/3 吞吐、3/3 资源。
"""

from __future__ import annotations

import math
import threading
import time
from typing import Any

_POWER_DT_S = 0.5
_REPEAT_P99_MIN_N = 20


def nearest_rank_percentile(values: list[float], p: float) -> float | None:
    """nearest-rank：排序后取下标 min(n-1, ceil(p/100 * n) - 1)。

    例：n=63、p=99 时下标是 62，也就是最慢的那一步。
    """
    if not values:
        return None
    ordered = sorted(values)
    n = len(ordered)
    idx = min(n - 1, math.ceil(p / 100.0 * n) - 1)
    if idx < 0:
        idx = 0
    return ordered[idx]


def _query_power_w() -> float | None:
    try:
        import power_probe_me
    except ImportError:
        return None
    try:
        mw = float(power_probe_me.query_mw())
    except Exception:
        return None
    if mw < 0.0:
        return None
    return mw / 1000.0


class PowerSampler:
    """generate 期间在旁路线程读 VDD_IN，间隔至少 0.5 秒。失败则全程 n/a。"""

    def __init__(self, dt_s: float = _POWER_DT_S) -> None:
        self.dt_s = max(float(dt_s), _POWER_DT_S)
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._samples: list[tuple[float, float]] = []
        self._thread: threading.Thread | None = None
        self._unavailable = False

    def start(self) -> PowerSampler:
        first = _query_power_w()
        if first is None:
            self._unavailable = True
            return self
        with self._lock:
            self._samples.append((time.perf_counter(), first))
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def _loop(self) -> None:
        while not self._stop.wait(self.dt_s):
            watts = _query_power_w()
            if watts is None:
                continue
            with self._lock:
                self._samples.append((time.perf_counter(), watts))

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self._unavailable:
            return
        last = _query_power_w()
        if last is None:
            return
        with self._lock:
            self._samples.append((time.perf_counter(), last))

    def summary(self, num_generated: int) -> dict[str, Any]:
        if self._unavailable:
            return {
                "power_w_mean": None,
                "power_w_max": None,
                "energy_j": None,
                "j_per_token": None,
                "samples": 0,
                "dt_s": self.dt_s,
                "reason": "本机没有 INA",
            }
        with self._lock:
            samples = list(self._samples)
        if not samples:
            return {
                "power_w_mean": None,
                "power_w_max": None,
                "energy_j": None,
                "j_per_token": None,
                "samples": 0,
                "dt_s": self.dt_s,
                "reason": "本机没有 INA",
            }
        watts = [w for _, w in samples]
        energy_j = 0.0
        for i in range(len(samples) - 1):
            dt = samples[i + 1][0] - samples[i][0]
            if dt > 0.0:
                energy_j += watts[i] * dt
        j_per_token = None
        if num_generated > 0:
            j_per_token = energy_j / float(num_generated)
        return {
            "power_w_mean": sum(watts) / len(watts),
            "power_w_max": max(watts),
            "energy_j": energy_j,
            "j_per_token": j_per_token,
            "samples": len(samples),
            "dt_s": self.dt_s,
            "reason": None,
        }


def derive_fields(
    raw: dict[str, Any],
    *,
    load_ms: float,
    vram_used_mib: float | None,
    vram_free_mib: float | None,
    power: dict[str, Any],
    concurrency: int = 1,
) -> dict[str, Any]:
    """从 GenerateTiming 原料和资源快照算出三块表要用的字段。"""
    prefill_ms = float(raw.get("prefill_ms") or 0.0)
    decode_ms = float(raw.get("decode_ms") or 0.0)
    decode_steps = int(raw.get("decode_steps") or 0)
    prompt_len = int(raw.get("prompt_len") or 0)
    itl = [float(x) for x in list(raw.get("itl_ms") or [])]
    e2e_ms = prefill_ms + decode_ms

    itl_mean = None
    if decode_steps > 0 and decode_ms > 0.0:
        itl_mean = decode_ms / float(decode_steps)

    decode_tok_s = None
    if decode_ms > 0.0 and decode_steps > 0:
        decode_tok_s = float(decode_steps) / (decode_ms / 1000.0)

    prefill_tok_s = None
    if prefill_ms > 0.0 and prompt_len > 0:
        prefill_tok_s = float(prompt_len) / (prefill_ms / 1000.0)

    request_s = None
    if e2e_ms > 0.0:
        request_s = 1000.0 / e2e_ms

    return {
        "ttft_ms": prefill_ms,
        "e2e_ms": e2e_ms,
        "itl_ms_mean": itl_mean,
        "itl_ms_p50": nearest_rank_percentile(itl, 50.0),
        "itl_ms_p90": nearest_rank_percentile(itl, 90.0),
        "itl_ms_p99": nearest_rank_percentile(itl, 99.0),
        "decode_steps": decode_steps,
        "concurrency": concurrency,
        "decode_tokens_per_s": decode_tok_s,
        "prefill_tok_s": prefill_tok_s,
        "request_s": request_s,
        "system_decode_tok_s": decode_tok_s,
        "load_ms": load_ms,
        "vram_used_mib": vram_used_mib,
        "vram_free_mib": vram_free_mib,
        "power_w_mean": power.get("power_w_mean"),
        "power_w_max": power.get("power_w_max"),
        "energy_j": power.get("energy_j"),
        "j_per_token": power.get("j_per_token"),
        "power_samples": int(power.get("samples") or 0),
        "power_dt_s": float(power.get("dt_s") or _POWER_DT_S),
        "power_reason": power.get("reason"),
    }


def _fmt_val(value: Any, spec: str) -> str:
    if value is None:
        return "n/a"
    if spec == "d":
        return f"{int(value)}"
    return format(float(value), spec)


def _row(name: str, value: Any, spec: str, unit: str, meaning: str) -> str:
    return f"{name:<18}{_fmt_val(value, spec):>12}  {unit:<8}{meaning}"


def _header() -> str:
    # 「字段」「数值」「单位」是汉字，终端里各占两列。这里按显示宽度把表头和下面的 ASCII 字段对齐。
    return f"{'字段':<16}{'数值':>10}  {'单位':<6}含义"


def format_report(fields: dict[str, Any]) -> str:
    """拼出文档锁死的三块 ASCII 表。"""
    p_reason = fields.get("power_reason")
    power_meaning = p_reason if p_reason else "答这一句时平均拉了多少瓦"
    pmax_meaning = p_reason if p_reason else "答这一句时瞬间最高拉了多少瓦"
    energy_meaning = p_reason if p_reason else "答完这一句一共用了多少电"
    jpt_meaning = p_reason if p_reason else "每吐出一个字平均用了多少电"

    lines = [
        "======== 1/3 延迟 ========",
        _header(),
        _row("ttft_ms", fields["ttft_ms"], ".1f", "ms", "等到第一个字冒出来要多久"),
        _row("e2e_ms", fields["e2e_ms"], ".1f", "ms", "整句答完要多久，不含加载模型"),
        _row(
            "itl_ms_mean",
            fields["itl_ms_mean"],
            ".2f",
            "ms",
            "开头之后，平均每个新字隔多久蹦出来",
        ),
        _row("itl_ms_p50", fields["itl_ms_p50"], ".2f", "ms", "这一句里一半的字不超过这个间隔"),
        _row("itl_ms_p90", fields["itl_ms_p90"], ".2f", "ms", "这一句里九成的字不超过这个间隔"),
        _row("itl_ms_p99", fields["itl_ms_p99"], ".2f", "ms", "这一句里最慢那几个字隔了多久"),
        _row("decode_steps", fields["decode_steps"], "d", "个", "第一个字之后又吐了几个字"),
        "",
        "======== 2/3 吞吐 ========",
        _header(),
        _row("concurrency", fields["concurrency"], "d", "路", "现在同时在答几句话"),
        _row(
            "decode_tokens_per_s",
            fields["decode_tokens_per_s"],
            ".2f",
            "tok/s",
            "每秒新吐出几个字",
        ),
        _row(
            "prefill_tok_s",
            fields["prefill_tok_s"],
            ".2f",
            "tok/s",
            "读你的问题有多快，每秒吞多少个输入字",
        ),
        _row(
            "request_s",
            fields["request_s"],
            ".2f",
            "req/s",
            "同样的话一句接一句问，每秒能答完几句",
        ),
        _row(
            "system_decode_tok_s",
            fields["system_decode_tok_s"],
            ".2f",
            "tok/s",
            "这块板子每秒一共吐几个字；现在只有一路所以和上一行相同",
        ),
        "",
        "======== 3/3 资源 ========",
        _header(),
        _row("load_ms", fields["load_ms"], ".1f", "ms", "模型搬进显存要多久，不是每次提问都付"),
        _row("vram_used_mib", fields["vram_used_mib"], ".2f", "MiB", "这句还在跑时显存用了多少"),
        _row("vram_free_mib", fields["vram_free_mib"], ".2f", "MiB", "这句还在跑时显存还剩多少"),
        _row("power_w_mean", fields["power_w_mean"], ".2f", "W", power_meaning),
        _row("power_w_max", fields["power_w_max"], ".2f", "W", pmax_meaning),
        _row("energy_j", fields["energy_j"], ".3f", "J", energy_meaning),
        _row("j_per_token", fields["j_per_token"], ".4f", "J/tok", jpt_meaning),
        f"power: samples={fields['power_samples']} dt_s={fields['power_dt_s']}",
    ]
    return "\n".join(lines)


def format_repeat_report(ttfts: list[float], itl_means: list[float]) -> str:
    n = len(ttfts)
    enough = n >= _REPEAT_P99_MIN_N
    p99_reason = "样本少于 20，不报跨请求 P99"
    ttft_p50 = nearest_rank_percentile(ttfts, 50.0)
    ttft_p99 = nearest_rank_percentile(ttfts, 99.0) if enough else None
    itl_p99 = nearest_rank_percentile(itl_means, 99.0) if enough else None
    ttft_p99_meaning = "多次提问里，最倒霉那几次等到首字要多久" if enough else p99_reason
    itl_p99_meaning = "多次提问里，打字最慢的那几次平均每个字隔多久" if enough else p99_reason
    lines = [
        "======== 1/3 延迟（跨请求）========",
        _header(),
        _row("n", n, "d", "次", "同样的话重复问了几次"),
        _row("ttft_ms_p50", ttft_p50, ".1f", "ms", "多次提问里，一半时候等到首字不超过这么久"),
        _row("ttft_ms_p99", ttft_p99, ".1f", "ms", ttft_p99_meaning),
        _row("itl_mean_p99", itl_p99, ".2f", "ms", itl_p99_meaning),
    ]
    return "\n".join(lines)
