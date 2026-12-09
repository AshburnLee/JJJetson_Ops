# 整机功率探针

Python：`power_probe_me`。C：`src/tools/power_probe.{h,cpp}`。和 `freq_probe_me` 一样是诊断工具，不要塞进每步 decode。

读 `/sys/class/hwmon/*/name` 为 `ina3221` 的节点，取 label 为 `VDD_IN` 的通道：毫伏乘毫安再除以 1000，得到毫瓦。这和 jtop 的 `Power TOT` 同口径。不要把 `VDD_CPU_GPU_CV` 和 `VDD_SOC` 再加进去，那两路已经包含在输入功率里。

例：4904 mV 乘 872 mA 得到 4276.288 mW，也就是约 4.28 W。

~~~python
import power_probe_me
mw = power_probe_me.query_mw()
watts = mw / 1000.0
~~~

找不到 INA 时 `query_mw` 抛错。产品脚本的 `infer_metrics.PowerSampler` 会把它收成资源块里的 `n/a`，推理照样成功。

测试：

~~~bash
./run_tests.sh --suite test_power_probe.py
~~~
