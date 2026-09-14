#include "linear.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cublas_utils.cuh>
#include <cuda_utils.cuh>

// y[out, T] = W[out, in] @ x[in, T]
// Phase A 只量化 W；input/output 仍是 F32。W half 也可用 cublasGemmEx，暂走 kernel。
static __global__ void linear_f16w_kernel(const float *__restrict__ input,
                                          const __half *__restrict__ weight,
                                          float *__restrict__ output, int in_features,
                                          int out_features, int num_tokens) {
    const int out_i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    if (out_i >= out_features || t >= num_tokens) {
        return;
    }

    const float *x_col = input + static_cast<int64_t>(t) * in_features;
    const __half *w_row = weight + static_cast<int64_t>(out_i) * in_features;
    float acc = 0.f;
    for (int k = 0; k < in_features; ++k) {
        acc += __half2float(w_row[k]) * x_col[k];
    }
    output[static_cast<int64_t>(t) * out_features + out_i] = acc;
}

static void linear_f16w_launch(cudaStream_t stream, const float *input, const void *weight,
                               float *output, int in_features, int out_features, int num_tokens) {
    const dim3 threads(256, 1, 1);
    const dim3 blocks((static_cast<unsigned>(out_features) + 255u) / 256u,
                      static_cast<unsigned>(num_tokens), 1);
    linear_f16w_kernel<<<blocks, threads, 0, stream>>>(
        input, static_cast<const __half *>(weight), output, in_features, out_features, num_tokens);
    LAUNCH_CHECK();
}

// 单 GEMM on device 接口
extern "C" void linear_forward_device(void *stream, void *cublas_handle, const float *input,
                                      const float *weight, float *output, int in_features,
                                      int out_features, int num_tokens) {
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    cublasHandle_t handle = static_cast<cublasHandle_t>(cublas_handle);

    CUBLAS_CHECK(cublasSetStream(handle, s));

    const float alpha = 1.f;
    const float beta = 0.f;
    // weight 是 row-major [out, in]，跟 PyTorch nn.Linear.weight 一样。
    // 例：in=2 out=2，W=[[1, 2], [3, 4]]，x=[1, 1]^T -> y=[3, 7]^T。
    CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, out_features, num_tokens,
                             in_features, &alpha, weight, in_features, input, in_features, &beta,
                             output, out_features));
}

extern "C" void linear_forward_device_f16w(void *stream, void *cublas_handle, const float *input,
                                           const void *weight, float *output, int in_features,
                                           int out_features, int num_tokens) {
    (void)cublas_handle;
    if (in_features <= 0 || out_features <= 0 || num_tokens <= 0 || input == nullptr ||
        weight == nullptr || output == nullptr) {
        std::fprintf(stderr, "linear_forward_device_f16w: invalid args in=%d out=%d tokens=%d\n",
                     in_features, out_features, num_tokens);
        return;
    }
    linear_f16w_launch(static_cast<cudaStream_t>(stream), input, weight, output, in_features,
                       out_features, num_tokens);
}
// TODO: add more perfomred GEMM path

// ======================== 仅供 Python 测试 ================================
extern "C" void linear_forward_host(float *input, float *weight, float *output, int in_features,
                                    int num_tokens, int out_features) {
    if (in_features <= 0 || out_features <= 0 || num_tokens <= 0) {
        std::fprintf(stderr,
                     "linear_forward_host: invalid in_features=%d out_features=%d num_tokens=%d\n",
                     in_features, out_features, num_tokens);
        return;
    }
    if (input == nullptr || weight == nullptr || output == nullptr) {
        std::fprintf(stderr, "linear_forward_host: null pointer argument\n");
        return;
    }

    const int64_t n_in_elem = static_cast<int64_t>(in_features) * num_tokens;
    const int64_t n_out_elem = static_cast<int64_t>(out_features) * num_tokens;

    float *d_x = nullptr;
    float *d_w = nullptr;
    float *d_y = nullptr;
    cudaStream_t stream;
    cublasHandle_t handle;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    CUBLAS_CHECK(cublasCreate(&handle));

    CUDA_CHECK(cudaMallocAsync(&d_x, static_cast<size_t>(n_in_elem) * sizeof(float), stream));
    CUDA_CHECK(cudaMallocAsync(
        &d_w, static_cast<size_t>(out_features) * in_features * sizeof(float), stream));
    CUDA_CHECK(cudaMallocAsync(&d_y, static_cast<size_t>(n_out_elem) * sizeof(float), stream));

    CUDA_CHECK(cudaMemcpyAsync(d_x, input, static_cast<size_t>(n_in_elem) * sizeof(float),
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_w, weight,
                               static_cast<size_t>(out_features) * in_features * sizeof(float),
                               cudaMemcpyHostToDevice, stream));

#if defined(MY_OPS_DEBUG)
    std::printf("linear_forward_host launch: in=%d out=%d tokens=%d\n", in_features, out_features,
                num_tokens);
    std::fflush(stdout);
#endif

    linear_forward_device(stream, handle, d_x, d_w, d_y, in_features, out_features, num_tokens);

    CUDA_CHECK(cudaMemcpyAsync(output, d_y, static_cast<size_t>(n_out_elem) * sizeof(float),
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    CUDA_CHECK(cudaFreeAsync(d_x, stream));
    CUDA_CHECK(cudaFreeAsync(d_w, stream));
    CUDA_CHECK(cudaFreeAsync(d_y, stream));
    CUDA_CHECK(cudaStreamDestroy(stream));
    CUBLAS_CHECK(cublasDestroy(handle));
}

// test only
extern "C" void linear_forward_host_f16w(float *input, const void *weight, float *output,
                                         int in_features, int num_tokens, int out_features) {
    if (in_features <= 0 || out_features <= 0 || num_tokens <= 0) {
        std::fprintf(stderr,
                     "linear_forward_host_f16w: invalid in_features=%d out_features=%d "
                     "num_tokens=%d\n",
                     in_features, out_features, num_tokens);
        return;
    }
    if (input == nullptr || weight == nullptr || output == nullptr) {
        std::fprintf(stderr, "linear_forward_host_f16w: null pointer argument\n");
        return;
    }

    const int64_t n_in_elem = static_cast<int64_t>(in_features) * num_tokens;
    const int64_t n_out_elem = static_cast<int64_t>(out_features) * num_tokens;
    const size_t w_bytes =
        static_cast<size_t>(out_features) * static_cast<size_t>(in_features) * sizeof(__half);

    float *d_x = nullptr;
    void *d_w = nullptr;
    float *d_y = nullptr;
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    CUDA_CHECK(cudaMallocAsync(&d_x, static_cast<size_t>(n_in_elem) * sizeof(float), stream));
    CUDA_CHECK(cudaMallocAsync(&d_w, w_bytes, stream));
    CUDA_CHECK(cudaMallocAsync(&d_y, static_cast<size_t>(n_out_elem) * sizeof(float), stream));

    CUDA_CHECK(cudaMemcpyAsync(d_x, input, static_cast<size_t>(n_in_elem) * sizeof(float),
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_w, weight, w_bytes, cudaMemcpyHostToDevice, stream));

    linear_forward_device_f16w(stream, nullptr, d_x, d_w, d_y, in_features, out_features,
                               num_tokens);

    CUDA_CHECK(cudaMemcpyAsync(output, d_y, static_cast<size_t>(n_out_elem) * sizeof(float),
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    CUDA_CHECK(cudaFreeAsync(d_x, stream));
    CUDA_CHECK(cudaFreeAsync(d_w, stream));
    CUDA_CHECK(cudaFreeAsync(d_y, stream));
    CUDA_CHECK(cudaStreamDestroy(stream));
}
