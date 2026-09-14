#pragma once

#include "weight_loader.h"

#ifdef __cplusplus
extern "C" {
#endif

// @see safetensors_reader.cpp — safetensors_read_file 块注释
int safetensors_read_file(const char *path, HostTensor **out_tensors, int *out_num_tensors);

// 一次只从磁盘读出一张权重表，转成 HostTensor 之后立刻调用调用方传来的函数（callback）。
// 那个函数不是对象，而是函数指针 SafetensorsStreamCallback。整模 load 时，
// 实际传进来的是 transformer_model.cpp 里的 hf_stream_load_callback，它负责
// 映射名字并把这一张表拷到 GPU。调用返回后，本函数立刻释放这张表的 host 内存。
//
// 为什么要这样做：整模 TinyLlama 大约 2.2GB。若先把整文件读进 host，再叠加
// create 已经占住的约 2.1GB GPU 权重槽，Orin 统一内存会在 load 中途被系统杀掉。
// 被调用的函数返回非 0 时，本函数中止后续读取。HostTensor 只在这一次调用期间有效。
typedef int (*SafetensorsStreamCallback)(const HostTensor *tensor, void *user_data);
int safetensors_stream_file(const char *path, SafetensorsStreamCallback callback, void *user_data);

#ifdef __cplusplus
}
#endif
