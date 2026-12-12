#include "linear.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cublas_utils.cuh>
#include <cuda_utils.cuh>

// cublasGemmEx 要求 A/B 同 dtype。W 已是 F16，x 仍是 F32，所以 GEMM 前把本步 x 拷成 F16。
// 这块 staging 按元素数只增不减，避免热路径每步 cudaMalloc；engine hidden 仍是 F32。
static __half *g_d_x_f16 = nullptr;
static size_t g_d_x_f16_elems = 0;

static __global__ void f32_to_f16_kernel(const float *__restrict__ src, __half *__restrict__ dst,
                                         int n) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) {
        dst[i] = __float2half(src[i]);
    }
}

static __half *linear_f16w_x_staging(size_t elems) {
    if (elems <= g_d_x_f16_elems) {
        return g_d_x_f16;
    }
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        std::fprintf(stderr, "linear_f16w_x_staging: sync failed: %s\n", cudaGetErrorString(err));
        return nullptr;
    }
    if (g_d_x_f16 != nullptr) {
        err = cudaFree(g_d_x_f16);
        g_d_x_f16 = nullptr;
        g_d_x_f16_elems = 0;
        if (err != cudaSuccess) {
            std::fprintf(stderr, "linear_f16w_x_staging: free failed: %s\n",
                         cudaGetErrorString(err));
            return nullptr;
        }
    }
    err = cudaMalloc(&g_d_x_f16, elems * sizeof(__half));
    if (err != cudaSuccess) {
        std::fprintf(stderr, "linear_f16w_x_staging: malloc failed: %s\n", cudaGetErrorString(err));
        g_d_x_f16 = nullptr;
        g_d_x_f16_elems = 0;
        return nullptr;
    }
    g_d_x_f16_elems = elems;
    return g_d_x_f16;
}

// 单 GEMM on device 接口
extern "C" int linear_forward_device(void *stream, void *cublas_handle, const float *input,
                                     const float *weight, float *output, int in_features,
                                     int out_features, int num_tokens) {
    if (in_features <= 0 || out_features <= 0 || num_tokens <= 0 || input == nullptr ||
        weight == nullptr || output == nullptr) {
        std::fprintf(stderr, "linear_forward_device: invalid args in=%d out=%d tokens=%d\n",
                     in_features, out_features, num_tokens);
        return -1;
    }
    if (cublas_handle == nullptr) {
        std::fprintf(stderr, "linear_forward_device: null cublas_handle\n");
        return -1;
    }

    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    cublasHandle_t handle = static_cast<cublasHandle_t>(cublas_handle);

    CUBLAS_CHECK_RETURN(cublasSetStream(handle, s));

    const float alpha = 1.f;
    const float beta = 0.f;
    // weight 是 row-major [out, in]，跟 PyTorch nn.Linear.weight 一样。
    // 例：in=2 out=2，W=[[1, 2], [3, 4]]，x=[1, 1]^T -> y=[3, 7]^T。
    CUBLAS_CHECK_RETURN(cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, out_features, num_tokens,
                                    in_features, &alpha, weight, in_features, input, in_features,
                                    &beta, output, out_features));
    return 0;
}

extern "C" int linear_forward_device_f16w(void *stream, void *cublas_handle, const float *input,
                                          const void *weight, float *output, int in_features,
                                          int out_features, int num_tokens) {
    if (in_features <= 0 || out_features <= 0 || num_tokens <= 0 || input == nullptr ||
        weight == nullptr || output == nullptr) {
        std::fprintf(stderr, "linear_forward_device_f16w: invalid args in=%d out=%d tokens=%d\n",
                     in_features, out_features, num_tokens);
        return -1;
    }
    if (cublas_handle == nullptr) {
        std::fprintf(stderr, "linear_forward_device_f16w: null cublas_handle\n");
        return -1;
    }

    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    cublasHandle_t handle = static_cast<cublasHandle_t>(cublas_handle);
    CUBLAS_CHECK_RETURN(cublasSetStream(handle, s));

    const int x_elems = in_features * num_tokens;
    __half *d_x_f16 = linear_f16w_x_staging(static_cast<size_t>(x_elems));
    if (d_x_f16 == nullptr) {
        return -1;
    }
    const int block = 256;
    const int grid = (x_elems + block - 1) / block;
    f32_to_f16_kernel<<<grid, block, 0, s>>>(input, d_x_f16, x_elems);
    LAUNCH_CHECK_RETURN();

    const float alpha = 1.f;
    const float beta = 0.f;
    // 与 F32 cublasSgemm 同一套 layout：W row-major [out, in] 用 OP_T，x 是 [in, T] col-major。
    // A/B 都是 F16，C 和累加是 F32。不开 W 的 F32 工作区。
    CUBLAS_CHECK_RETURN(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, out_features, num_tokens,
                                     in_features, &alpha, weight, CUDA_R_16F, in_features, d_x_f16,
                                     CUDA_R_16F, in_features, &beta, output, CUDA_R_32F,
                                     out_features, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
    return 0;
}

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

    if (linear_forward_device(stream, handle, d_x, d_w, d_y, in_features, out_features,
                              num_tokens) != 0) {
        std::fprintf(stderr, "linear_forward_host: device gemm failed\n");
        CUDA_CHECK(cudaFreeAsync(d_x, stream));
        CUDA_CHECK(cudaFreeAsync(d_w, stream));
        CUDA_CHECK(cudaFreeAsync(d_y, stream));
        CUDA_CHECK(cudaStreamDestroy(stream));
        CUBLAS_CHECK(cublasDestroy(handle));
        return;
    }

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
    cublasHandle_t handle;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    CUBLAS_CHECK(cublasCreate(&handle));

    CUDA_CHECK(cudaMallocAsync(&d_x, static_cast<size_t>(n_in_elem) * sizeof(float), stream));
    CUDA_CHECK(cudaMallocAsync(&d_w, w_bytes, stream));
    CUDA_CHECK(cudaMallocAsync(&d_y, static_cast<size_t>(n_out_elem) * sizeof(float), stream));

    CUDA_CHECK(cudaMemcpyAsync(d_x, input, static_cast<size_t>(n_in_elem) * sizeof(float),
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_w, weight, w_bytes, cudaMemcpyHostToDevice, stream));

    if (linear_forward_device_f16w(stream, handle, d_x, d_w, d_y, in_features, out_features,
                                   num_tokens) != 0) {
        std::fprintf(stderr, "linear_forward_host_f16w: device gemm failed\n");
        CUDA_CHECK(cudaFreeAsync(d_x, stream));
        CUDA_CHECK(cudaFreeAsync(d_w, stream));
        CUDA_CHECK(cudaFreeAsync(d_y, stream));
        CUDA_CHECK(cudaStreamDestroy(stream));
        CUBLAS_CHECK(cublasDestroy(handle));
        return;
    }

    CUDA_CHECK(cudaMemcpyAsync(output, d_y, static_cast<size_t>(n_out_elem) * sizeof(float),
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    CUDA_CHECK(cudaFreeAsync(d_x, stream));
    CUDA_CHECK(cudaFreeAsync(d_w, stream));
    CUDA_CHECK(cudaFreeAsync(d_y, stream));
    CUDA_CHECK(cudaStreamDestroy(stream));
    CUBLAS_CHECK(cublasDestroy(handle));
}
