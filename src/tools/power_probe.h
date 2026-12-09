#pragma once

#ifdef __cplusplus
extern "C" {
#endif

// 读 Jetson INA3221 的 VDD_IN，单位毫瓦。成功返回 0。
// 例：4904 mV 乘 872 mA 得到 4276.288 mW。
// 找不到 ina3221 或没有 VDD_IN 通道时返回 -1，调用方打 n/a，不要让推理失败。
int power_probe_query_mw(double *out_mw);

#ifdef __cplusplus
}
#endif
