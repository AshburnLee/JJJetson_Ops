#ifndef CUDA_UTILS_H_
#define CUDA_UTILS_H_
// for Engine（host TU 翻译单元）
#pragma once

#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

// 仍是 void 的测试包装 / create / destroy 用这一组。失败会结束进程。
// 返回 int 的生产 API 必须用下面的 *_RETURN，把错误交给调用方。
#define CUDA_CHECK(call)                                                                           \
    do {                                                                                           \
        cudaError_t error = call;                                                                  \
        if (error != cudaSuccess) {                                                                \
            fprintf(stderr, "CUDA error at %s:%d - %s\n", __FILE__, __LINE__,                      \
                    cudaGetErrorString(error));                                                    \
            exit(EXIT_FAILURE);                                                                    \
        }                                                                                          \
    } while (0)

#define LAUNCH_CHECK()                                                                             \
    do {                                                                                           \
        cudaError_t error = cudaGetLastError();                                                    \
        if (error != cudaSuccess) {                                                                \
            fprintf(stderr, "Kernel launch failed at %s:%d - %s\n", __FILE__, __LINE__,            \
                    cudaGetErrorString(error));                                                    \
            exit(EXIT_FAILURE);                                                                    \
        }                                                                                          \
    } while (0)

// 例：cudaMalloc 失败 -> 本函数 return -1，调用方 destroy 已有对象，进程继续。
#define CUDA_CHECK_RETURN(call)                                                                    \
    do {                                                                                           \
        cudaError_t error = call;                                                                  \
        if (error != cudaSuccess) {                                                                \
            fprintf(stderr, "CUDA error at %s:%d - %s\n", __FILE__, __LINE__,                      \
                    cudaGetErrorString(error));                                                    \
            return -1;                                                                             \
        }                                                                                          \
    } while (0)

#define LAUNCH_CHECK_RETURN()                                                                      \
    do {                                                                                           \
        cudaError_t error = cudaGetLastError();                                                    \
        if (error != cudaSuccess) {                                                                \
            fprintf(stderr, "Kernel launch failed at %s:%d - %s\n", __FILE__, __LINE__,            \
                    cudaGetErrorString(error));                                                    \
            return -1;                                                                             \
        }                                                                                          \
    } while (0)

#endif // CUDA_UTILS_H_
