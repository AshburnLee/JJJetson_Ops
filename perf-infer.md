# 22 层产品脚本墙钟

`py/run_tinyllama_22layer.py` 的 load / prefill / decode。算子 kernel 的实现要点和 duration 见 [perf-ops.md](perf-ops.md)。


# 优化 timeline

固定命令、同一 prompt。只汇总均值。P0 是 `itl_ms_mean` 和 `decode_tokens_per_s`。`load_ms` 不当加速证据。以后每做完一刀，在这里加一列，细表仍写在上面各节。

优化1 的数字用「更完整性能数据」三趟均值。base 当时还没有逐步 ITL 和功耗，那些格子是 n/a。TTFT 在 base 上等于当时的 `prefill_ms`。

~~~
指标                单位      base     优化1          vs base
                                GEMM 前   F16w->GemmEx
────────────────────────────────────────────────────────────
itl_ms_mean         ms       288.01      55.74        5.17x
decode_tokens_per_s tok/s      3.47      17.94        5.17x
ttft_ms             ms       6133.1      386.5       15.87x
e2e_ms              ms      24277.9     3898.3        6.23x
itl_ms_p50          ms          n/a      54.84           —
itl_ms_p90          ms          n/a      55.16           —
itl_ms_p99          ms          n/a      93.51           —
prefill_tok_s       tok/s      3.91      62.11       15.89x
request_s           req/s      0.04       0.26        6.50x
vram_used_mib       MiB     3374.66    3411.26        1.01x
power_w_mean        W           n/a      10.59           —
j_per_token         J/tok       n/a     0.3353           —
load_ms             ms      14254.2     9470.4     不当验收
~~~

优化1 做的事：最热的 F16w Linear 从 naive MAC 换成 `cublasGemmEx`。decode 大约快 5.2 倍，首字大约快 16 倍。显存几乎没动。功耗列从这一刀之后才有。


# 性能base：完整的tinyLlama 推理 作为

这是改 Linear GEMM 之前的对照。E1 只拿 **decode tokens/s** 和 **decode_ms_per_token** 说快了；不要用 load 变短当优化成功。

固定命令（conda 环境 `cuda-ops`，`PYTHONPATH` 含 `python/`）：

~~~
python py/run_tinyllama_22layer.py --prompt 介绍你自己 --max-new 64 --max-seq 256 --top-k 1 --seed 0
~~~

环境（2026-12-08，同一条命令连跑三趟，`multi-user.target`）：

~~~
机器              Jetson Orin，CUDA 可见总量约 3602 MiB
boot              multi-user.target（无 GNOME）
nvpmodel          MAXN_SUPER
编译              Release，NVTX 关
权重              TinyLlama-1.1B-Chat 22 层 F16
prompt_len        24（对话模板之后）
max_new           64，greedy top_k=1，decode_steps=63
~~~

墙钟（单位：load/prefill/decode 为毫秒）：

~~~
趟      load_ms   prefill_ms   decode_ms   ms/token   tokens/s
1       10915.3      6124.6     18131.3     287.80       3.47
2       15462.8      6129.8     18142.3     287.97       3.47
3       16384.4      6144.9     18160.9     288.27       3.47
均值    14254.2      6133.1     18144.8     288.01       3.47
~~~

优化优先级（按表头从右往左，后三列是同一件事）：

~~~
优先级   列                         均值        为什么
P0      decode_ms / ms/token /
        tokens/s                   18145 ms
                                   288 ms/tok   = ms/token = 18131.3 / 63 = 287.80，63 / 18.1313 ≈ 3.47
                                   3.47 tok/s   三列是同一段 decode。模型常驻后
                                                用户每问一句都要付。63（64-1，第一步算在prefill中） 步里每步
                                                都跑 22 层 Linear，E1 换 GEMM
                                                就打这里。验收只看 ms/token 和
                                                tokens/s，decode_ms 跟着变。
P1      prefill_ms                  6133 ms     热启动的 time to first token。
                                                同样是 22 层 Linear，E1 会捎带
                                                变快，但步数少、不当第一 KPI。
P2      load_ms                    14254 ms     进程里付一次，磁盘和 malloc 为主。
                                                三趟从 10.9s 晃到 16.4s，不当
                                                优化成功标准。
~~~

E1 对照用均值：**288.01 ms/token**，**3.47 token/s**。prefill 三趟几乎一样。load 第一趟明显更短，后面两趟到 15～16 秒，波动大。

第 1 趟显存（`vram_probe_me.print_mem`）：

~~~
打点                    free MiB    used≈ MiB
infer_before_create        1862.74      1739.18
infer_after_load            443.15      3158.77
infer_after_ie_create       384.84      3217.09
infer_after_generate        227.27      3374.66
infer_after_destroy        1934.21      1667.71
~~~

第 2 趟 `infer_before_create` free 为 1754.27 MiB，仍然 load 成功，所以 1800 MiB 不是硬门槛。开着 GNOME、free 大约 1.0～1.1GB 时仍会被内核 `Killed`。同一 case 的 nsys 里，prefill 和 decode 中 launch 次数最多、累计 GPU 时间最长的都是 `linear_f16w_kernel`（`linear_forward_device_f16w` 的 naive MAC）。这就是 E1 要换掉的那条。


# 性能优化1：将最热kernel 改为 cublas 高性能实现后

E1：`linear_forward_device_f16w` 改走 `cublasGemmEx`（本步 x 转 F16，F16×F16 累加 F32）。F32 Linear、embed、lm_head 没动。命令、prompt、max_new 与 E0 相同。

环境（2026-12-09，同一条命令；趟 1 开着 nsys，趟 2、3 是裸跑）：

~~~
机器 / boot / nvpmodel / 编译 / 权重 / prompt    同 E0
decode_steps                                      63
greedy 输出                                       与 E0 同一段英文（new_ids 相同）
~~~

墙钟（单位：load/prefill/decode 为毫秒）：

~~~
趟      load_ms   prefill_ms   decode_ms   ms/token   tokens/s   备注
1       13378.8       605.7      4046.0      64.22      15.57    nsys 开着
2        9747.9       421.6      3563.9      56.57      17.68    裸跑
3        9403.3       408.9      3542.9      56.24      17.78    裸跑
均值
(2+3)    9575.6       415.3      3553.4      56.41      17.73    KPI 只用裸跑
~~~

对照 E0 均值（KPI 只用 ms/token 和 tokens/s）：👍👍

~~~
                    E0 均值      E1 裸跑均值    倍数
ms/token             288.01          56.41     5.11x
tokens/s               3.47          17.73     5.11x
prefill_ms            6133.1         415.3    14.77x
load_ms              14254.2        9575.6     不当验收
~~~

数倍达标，不到一个数量级。prefill 也快，因为同一条 Linear。load 仍然波动，不当成功标准。趟 1 比裸跑慢，是 nsys 开销，不进 KPI 均值。

趟 2 显存：

~~~
打点                    free MiB    used≈ MiB
infer_before_create        2185.92      1416.00
infer_after_load            351.57      3250.35
infer_after_ie_create       233.27      3368.66
infer_after_generate        197.63      3404.29
infer_after_destroy        1902.70      1699.23
~~~

# 性能优化1 的更完整性能数据

E1 落地之后、三块指标表接上之后的对照。以后说快了、省了、抖不抖，都和这里的均值比。命令、prompt、max_new、greedy 与 E0 / E1 相同。三趟都是裸跑，没有开 nsys。

环境（2026-12-09）：

~~~
机器 / boot / nvpmodel / 编译 / 权重 / prompt    同 E0
decode_steps                                      63
concurrency                                       1
greedy 输出                                       与 E0 / E1 同一段英文
~~~

## 延迟（单位：ms；decode_steps 为个数）：

~~~
趟      ttft_ms   e2e_ms   itl_mean   itl_p50   itl_p90   itl_p99   steps
1         381.3   3907.4      55.97     54.89     55.19     97.15      63
2         395.7   3890.5      55.47     54.97     55.25     85.57      63
3         382.5   3897.0      55.79     54.67     55.05     97.81      63
均值      386.5   3898.3      55.74     54.84     55.16     93.51      63
~~~

## 吞吐：

~~~
趟      tok/s   prefill_tok_s   request_s   system_tok_s
1       17.87           62.93        0.26          17.87
2       18.03           60.66        0.26          18.03
3       17.93           62.74        0.26          17.93
均值    17.94           62.11        0.26          17.94
~~~

## 资源（显存是 generate 刚结束那一瞬的 used / free；load 不当加速证据）：

~~~
趟      load_ms   vram_used   vram_free   W_mean   W_max   energy_j   J/tok
1       10045.6     3410.20      191.73    10.56    13.10     21.656  0.3384
2        9221.2     3414.81      187.12    10.60    13.18     21.420  0.3347
3        9144.5     3408.76      193.17    10.62    13.22     21.295  0.3327
均值     9470.4     3411.26      190.67    10.59    13.17     21.457  0.3353
~~~

以后对照用均值：**55.74 ms/token**，**17.94 token/s**。和 E1 裸跑均值 56.41 ms、17.73 tok/s 同一量级，计时钩子没有把 decode 量成另一套世界。TTFT 均值 386.5 ms。generate 结束时显存 used 均值 3411 MiB。J/token 均值 0.3353，功率只采到 3 个点，这一列看量级即可。

P0 仍是 `itl_ms_mean` 和 `decode_tokens_per_s`。`load_ms`、`request_s` 不当优化成功标准。`itl_ms_p99` 三趟里有一趟到 85.57、另外两趟约 97，尾巴比均值晃得大，优化抖动时看它。
