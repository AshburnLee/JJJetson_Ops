#pragma once

#ifdef __cplusplus
extern "C" {
#endif

// 成功返回 0，失败返回 -1。weight：row-major [out, in]，与 PyTorch nn.Linear.weight 相同。
// 例：in=2 out=2，W=[[1,2],[3,4]]，x=[1,1] -> 返回 0 且 y=[3,7]；in_features=0 -> 返回 -1。
int linear_forward_device(void *stream, void *cublas_handle, const float *input,
                          const float *weight, float *output, int in_features, int out_features,
                          int num_tokens);

// F16 权重 + F32 激活。weight 是 IEEE half，layout 同上；input/output 仍 F32。
// 同一例子：W 存 half，成功时 y 仍是 [3,7]。走 cublasGemmEx（本步 x 转 F16 再乘，y 仍 F32）。
int linear_forward_device_f16w(void *stream, void *cublas_handle, const float *input,
                               const void *weight, float *output, int in_features, int out_features,
                               int num_tokens);

// 测试：host H2D → linear_forward_device → D2H（仅供 Python binding）
void linear_forward_host(float *input, float *weight, float *output, int in_features,
                         int num_tokens, int out_features);

// 测试：weight_host 是 IEEE half 字节（out*in*2）
void linear_forward_host_f16w(float *input, const void *weight, float *output, int in_features,
                              int num_tokens, int out_features);

#ifdef __cplusplus
}
#endif
