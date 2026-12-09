#
# src/bindings/CMakeLists.txt
# - 目标: 为每个 Python 扩展 ( *_me ) 定义 MODULE 库
# - 用途: 将对应的 binding.cpp 与 CUDA OBJECT 库链接, 生成可被 Python import 的 .so
# - 关键逻辑:
#   * include_directories 引入 Python3 与公共 include/
#   * set_python_module_props 统一去掉 lib 前缀, 并把 .so 输出到顶层定义的 python/ 目录
#   * 对每个算子 (gated_unary/rope/q8_1/fa/cpy_*/moe_top_k/roll) 建立 MODULE target,
#     链接到各自的 CUDA OBJECT target 与 pybind11/Python/CUDA 运行库
#
include_directories(
  ${Python3_INCLUDE_DIRS}
  ${MY_OPS_INCLUDE_DIRS}
)

function(set_python_module_props target_name)
  set_target_properties(${target_name} PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${MY_OPS_PYTHON_OUTPUT_DIR}"
    PREFIX ""
  )
endfunction()

add_library(gated_unary_me MODULE
  gated_unary_binding.cpp
  $<TARGET_OBJECTS:gated_unary_cuda>
)

target_link_libraries(gated_unary_me PRIVATE
  pybind11::module
  ${Python3_LIBRARIES}
  cuda
  cudart
)

set_python_module_props(gated_unary_me)

add_library(rope_me MODULE
  rope_neox_binding.cpp
  $<TARGET_OBJECTS:rope_cuda>
)

target_link_libraries(rope_me PRIVATE
  pybind11::module
  ${Python3_LIBRARIES}
  cuda
  cudart
)

set_python_module_props(rope_me)

add_library(rope_search_table_me MODULE
  rope_neox_search_table_binding.cpp
  $<TARGET_OBJECTS:rope_search_table_cuda>
)

target_link_libraries(rope_search_table_me PRIVATE
  pybind11::module
  ${Python3_LIBRARIES}
  cuda
  cudart
)

set_python_module_props(rope_search_table_me)

add_library(rope_global_cache_me MODULE
  rope_neox_global_cache_binding.cpp
  $<TARGET_OBJECTS:rope_global_cache_cuda>
  $<TARGET_OBJECTS:rope_model>
)

target_link_libraries(rope_global_cache_me PRIVATE
  pybind11::module
  ${Python3_LIBRARIES}
  cuda
  cudart
)

set_python_module_props(rope_global_cache_me)

add_library(q8_1_me MODULE
  q8_1_binding.cpp
  $<TARGET_OBJECTS:q8_1_cuda>
)

target_link_libraries(q8_1_me PRIVATE
  pybind11::module
  ${Python3_LIBRARIES}
  cuda
  cudart
)

set_python_module_props(q8_1_me)

add_library(mm_q4_0_q8_1_me MODULE
  mm_q4_0_q8_1_binding.cpp
  $<TARGET_OBJECTS:mm_q4_0_q8_1_cuda>
  $<TARGET_OBJECTS:q8_1_cuda>
)

target_link_libraries(mm_q4_0_q8_1_me PRIVATE
  pybind11::module
  ${Python3_LIBRARIES}
  cuda
  cudart
)

set_python_module_props(mm_q4_0_q8_1_me)

add_library(fa_me MODULE
  fa_binding.cpp
  $<TARGET_OBJECTS:fa_two_pass_cuda>
  $<TARGET_OBJECTS:fa_one_pass_cuda>
  $<TARGET_OBJECTS:fa_one_pass_parallel_cuda>
  $<TARGET_OBJECTS:fa_double_buffer_cuda>
)

target_link_libraries(fa_me PRIVATE
  pybind11::module
  ${Python3_LIBRARIES}
  cuda
  cudart
)

set_python_module_props(fa_me)

add_library(fa_tc_me MODULE
  fa_tc_binding.cpp
  $<TARGET_OBJECTS:fa_one_pass_parallel_tc_cuda>
  $<TARGET_OBJECTS:fa_one_pass_parallel_tc_true_cuda>
  $<TARGET_OBJECTS:fa_double_buffer_cuda>
)

target_link_libraries(fa_tc_me PRIVATE
  pybind11::module
  ${Python3_LIBRARIES}
  cuda
  cudart
)

set_python_module_props(fa_tc_me)

add_library(cpy_continue_me MODULE
  cpy_continue_binding.cpp
  $<TARGET_OBJECTS:cpy_continue_cuda>
)

target_link_libraries(cpy_continue_me PRIVATE
  pybind11::module
  ${Python3_LIBRARIES}
  cuda
  cudart
)

set_python_module_props(cpy_continue_me)

add_library(cpy_transpose_me MODULE
  cpy_transpose_binding.cpp
  $<TARGET_OBJECTS:cpy_transpose_cuda>
)

target_link_libraries(cpy_transpose_me PRIVATE
  pybind11::module
  ${Python3_LIBRARIES}
  cuda
  cudart
)

set_python_module_props(cpy_transpose_me)

add_library(moe_top_k_me MODULE
  moe_top_k_binding.cpp
  $<TARGET_OBJECTS:moe_top_k_cuda>
)

target_link_libraries(moe_top_k_me PRIVATE
  pybind11::module
  ${Python3_LIBRARIES}
  cuda
  cudart
)

set_python_module_props(moe_top_k_me)

add_library(moe_dispatch_me MODULE
  moe_dispatch_binding.cpp
  $<TARGET_OBJECTS:moe_dispatch_cuda>
)

target_link_libraries(moe_dispatch_me PRIVATE
  pybind11::module
  ${Python3_LIBRARIES}
  cuda
  cudart
)

set_python_module_props(moe_dispatch_me)

add_library(moe_dispatch_sota_me MODULE
  moe_dispatch_sota_binding.cpp
  $<TARGET_OBJECTS:moe_dispatch_sota_cuda>
)

target_link_libraries(moe_dispatch_sota_me PRIVATE
  pybind11::module
  ${Python3_LIBRARIES}
  cuda
  cudart
)

set_python_module_props(moe_dispatch_sota_me)

add_library(moe_combine_me MODULE
  moe_combine_binding.cpp
  $<TARGET_OBJECTS:moe_combine_cuda>
)

target_link_libraries(moe_combine_me PRIVATE
  pybind11::module
  ${Python3_LIBRARIES}
  cuda
  cudart
)

set_python_module_props(moe_combine_me)

add_library(moe_combine_sota_me MODULE
  moe_combine_sota_binding.cpp
  $<TARGET_OBJECTS:moe_combine_sota_cuda>
)

target_link_libraries(moe_combine_sota_me PRIVATE
  pybind11::module
  ${Python3_LIBRARIES}
  cuda
  cudart
)

set_python_module_props(moe_combine_sota_me)

add_library(moe_pipeline_sota_me MODULE
  moe_pipeline_sota_binding.cpp
  $<TARGET_OBJECTS:moe_pipeline_sota_cuda>
  $<TARGET_OBJECTS:swiglu_cuda>
  $<TARGET_OBJECTS:moe_top_k_cuda>
  $<TARGET_OBJECTS:moe_dispatch_sota_cuda>
  $<TARGET_OBJECTS:moe_combine_sota_cuda>
)

target_link_libraries(moe_pipeline_sota_me PRIVATE
  pybind11::module
  ${Python3_LIBRARIES}
  cuda
  cudart
)

set_python_module_props(moe_pipeline_sota_me)

add_library(moe_cuda_graph_instance_container_me MODULE
  moe_cuda_graph_instance_container_binding.cpp
  $<TARGET_OBJECTS:moe_engine>
  $<TARGET_OBJECTS:moe_pipeline_sota_cuda>
  $<TARGET_OBJECTS:swiglu_cuda>
  $<TARGET_OBJECTS:moe_top_k_cuda>
  $<TARGET_OBJECTS:moe_dispatch_sota_cuda>
  $<TARGET_OBJECTS:moe_combine_sota_cuda>
)

target_link_libraries(moe_cuda_graph_instance_container_me PRIVATE
  pybind11::module
  ${Python3_LIBRARIES}
  cuda
  cudart
)

set_python_module_props(moe_cuda_graph_instance_container_me)

add_library(moe_runner_me MODULE
  moe_runner_binding.cpp
  $<TARGET_OBJECTS:moe_engine>
  $<TARGET_OBJECTS:moe_pipeline_sota_cuda>
  $<TARGET_OBJECTS:swiglu_cuda>
  $<TARGET_OBJECTS:moe_top_k_cuda>
  $<TARGET_OBJECTS:moe_dispatch_sota_cuda>
  $<TARGET_OBJECTS:moe_combine_sota_cuda>
)

target_link_libraries(moe_runner_me PRIVATE
  pybind11::module
  ${Python3_LIBRARIES}
  cuda
  cudart
)

set_python_module_props(moe_runner_me)

add_library(moe_pipeline_me MODULE
  moe_pipeline_binding.cpp
  $<TARGET_OBJECTS:moe_pipeline_cuda>
  $<TARGET_OBJECTS:swiglu_cuda>
  $<TARGET_OBJECTS:moe_dispatch_cuda>
  $<TARGET_OBJECTS:moe_combine_cuda>
)

target_link_libraries(moe_pipeline_me PRIVATE
  pybind11::module
  ${Python3_LIBRARIES}
  CUDA::cublas
  cuda
  cudart
)

set_python_module_props(moe_pipeline_me)

add_library(roll_me MODULE
  roll_binding.cpp
  $<TARGET_OBJECTS:roll_cuda>
)

target_link_libraries(roll_me PRIVATE
  pybind11::module
  ${Python3_LIBRARIES}
  cuda
  cudart
)

set_python_module_props(roll_me)

add_library(rms_norm_me MODULE
  rms_norm_binding.cpp
  $<TARGET_OBJECTS:rms_norm_cuda>
)

target_link_libraries(rms_norm_me PRIVATE
  pybind11::module
  ${Python3_LIBRARIES}
  cuda
  cudart
)

set_python_module_props(rms_norm_me)

add_library(layer_norm_me MODULE
  layer_norm_binding.cpp
  $<TARGET_OBJECTS:layer_norm_cuda>
)

target_link_libraries(layer_norm_me PRIVATE
  pybind11::module
  ${Python3_LIBRARIES}
  cuda
  cudart
)

set_python_module_props(layer_norm_me)

add_library(rms_norm_fused_add_me MODULE
  rms_norm_fused_add_binding.cpp
  $<TARGET_OBJECTS:rms_norm_fused_add_cuda>
)

target_link_libraries(rms_norm_fused_add_me PRIVATE
  pybind11::module
  ${Python3_LIBRARIES}
  cuda
  cudart
)

set_python_module_props(rms_norm_fused_add_me)

add_library(linear_me MODULE
  linear_binding.cpp
  $<TARGET_OBJECTS:linear_cuda>
)

target_link_libraries(linear_me PRIVATE
  pybind11::module
  ${Python3_LIBRARIES}
  CUDA::cublas
  cuda
  cudart
)

set_python_module_props(linear_me)

add_library(elementwise_me MODULE
  elementwise_binding.cpp
  $<TARGET_OBJECTS:elementwise_cuda>
)

target_link_libraries(elementwise_me PRIVATE
  pybind11::module
  ${Python3_LIBRARIES}
  cuda
  cudart
)

set_python_module_props(elementwise_me)

add_library(qkv_pack_fp16_me MODULE
  qkv_pack_fp16_binding.cpp
  $<TARGET_OBJECTS:qkv_pack_fp16_cuda>
)

target_link_libraries(qkv_pack_fp16_me PRIVATE
  pybind11::module
  ${Python3_LIBRARIES}
  cuda
  cudart
)

set_python_module_props(qkv_pack_fp16_me)

add_library(fa_dst_unpack_me MODULE
  fa_dst_unpack_binding.cpp
  $<TARGET_OBJECTS:fa_dst_unpack_cuda>
)

target_link_libraries(fa_dst_unpack_me PRIVATE
  pybind11::module
  ${Python3_LIBRARIES}
  cuda
  cudart
)

set_python_module_props(fa_dst_unpack_me)

add_library(transformer_runner_me MODULE
  transformer_runner_binding.cpp
  $<TARGET_OBJECTS:transformer_engine>
  $<TARGET_OBJECTS:linear_cuda>
  $<TARGET_OBJECTS:swiglu_cuda>
  $<TARGET_OBJECTS:rms_norm_fused_add_cuda>
  $<TARGET_OBJECTS:elementwise_cuda>
  $<TARGET_OBJECTS:qkv_pack_fp16_cuda>
  $<TARGET_OBJECTS:fa_dst_unpack_cuda>
  $<TARGET_OBJECTS:kv_cache_cuda>
  $<TARGET_OBJECTS:kv_cache_model>
  $<TARGET_OBJECTS:fa_double_buffer_cuda>
  $<TARGET_OBJECTS:rope_global_cache_cuda>
  $<TARGET_OBJECTS:rope_model>
)

target_link_libraries(transformer_runner_me PRIVATE
  pybind11::module
  ${Python3_LIBRARIES}
  CUDA::cublas
  cuda
  cudart
)

set_python_module_props(transformer_runner_me)

add_library(weight_loader_me MODULE
  weight_loader_binding.cpp
  $<TARGET_OBJECTS:weight_loader_model>
)

target_link_libraries(weight_loader_me PRIVATE
  pybind11::module
  ${Python3_LIBRARIES}
)

set_python_module_props(weight_loader_me)

add_library(vram_probe_me MODULE
  vram_probe_binding.cpp
  $<TARGET_OBJECTS:vram_probe_model>
)

target_link_libraries(vram_probe_me PRIVATE
  pybind11::module
  ${Python3_LIBRARIES}
  CUDA::cudart
)

set_python_module_props(vram_probe_me)

add_library(freq_probe_me MODULE
  freq_probe_binding.cpp
  $<TARGET_OBJECTS:freq_probe_model>
)

target_link_libraries(freq_probe_me PRIVATE
  pybind11::module
  ${Python3_LIBRARIES}
)

set_python_module_props(freq_probe_me)

add_library(power_probe_me MODULE
  power_probe_binding.cpp
  $<TARGET_OBJECTS:power_probe_model>
)

target_link_libraries(power_probe_me PRIVATE
  pybind11::module
  ${Python3_LIBRARIES}
)

set_python_module_props(power_probe_me)

add_library(transformer_model_me MODULE
  transformer_model_binding.cpp
  $<TARGET_OBJECTS:transformer_model>
  $<TARGET_OBJECTS:rope_model>
  $<TARGET_OBJECTS:weight_loader_model>
  $<TARGET_OBJECTS:embed_cuda>
  $<TARGET_OBJECTS:lm_head_cuda>
  $<TARGET_OBJECTS:rms_norm_cuda>
)

target_link_libraries(transformer_model_me PRIVATE
  pybind11::module
  ${Python3_LIBRARIES}
  CUDA::cudart
  CUDA::cublas
)

set_python_module_props(transformer_model_me)

add_library(inference_engine_me MODULE
  inference_engine_binding.cpp
  $<TARGET_OBJECTS:inference_engine>
  $<TARGET_OBJECTS:transformer_engine>
  $<TARGET_OBJECTS:transformer_model>
  $<TARGET_OBJECTS:kv_cache_model>
  $<TARGET_OBJECTS:kv_cache_cuda>
  $<TARGET_OBJECTS:rope_model>
  $<TARGET_OBJECTS:weight_loader_model>
  $<TARGET_OBJECTS:embed_cuda>
  $<TARGET_OBJECTS:lm_head_cuda>
  $<TARGET_OBJECTS:sampler_top_k_cuda>
  $<TARGET_OBJECTS:sampler_top_p_cuda>
  $<TARGET_OBJECTS:rms_norm_cuda>
  $<TARGET_OBJECTS:linear_cuda>
  $<TARGET_OBJECTS:swiglu_cuda>
  $<TARGET_OBJECTS:rms_norm_fused_add_cuda>
  $<TARGET_OBJECTS:elementwise_cuda>
  $<TARGET_OBJECTS:qkv_pack_fp16_cuda>
  $<TARGET_OBJECTS:fa_dst_unpack_cuda>
  $<TARGET_OBJECTS:fa_double_buffer_cuda>
  $<TARGET_OBJECTS:rope_global_cache_cuda>
)

target_link_libraries(inference_engine_me PRIVATE
  pybind11::module
  ${Python3_LIBRARIES}
  CUDA::cudart
  CUDA::cublas
)

set_python_module_props(inference_engine_me)

add_library(generate_loop_me MODULE
  generate_loop_binding.cpp
  $<TARGET_OBJECTS:generate_loop>
  $<TARGET_OBJECTS:inference_engine>
  $<TARGET_OBJECTS:transformer_engine>
  $<TARGET_OBJECTS:transformer_model>
  $<TARGET_OBJECTS:kv_cache_model>
  $<TARGET_OBJECTS:kv_cache_cuda>
  $<TARGET_OBJECTS:rope_model>
  $<TARGET_OBJECTS:weight_loader_model>
  $<TARGET_OBJECTS:embed_cuda>
  $<TARGET_OBJECTS:lm_head_cuda>
  $<TARGET_OBJECTS:sampler_top_k_cuda>
  $<TARGET_OBJECTS:sampler_top_p_cuda>
  $<TARGET_OBJECTS:rms_norm_cuda>
  $<TARGET_OBJECTS:linear_cuda>
  $<TARGET_OBJECTS:swiglu_cuda>
  $<TARGET_OBJECTS:rms_norm_fused_add_cuda>
  $<TARGET_OBJECTS:elementwise_cuda>
  $<TARGET_OBJECTS:qkv_pack_fp16_cuda>
  $<TARGET_OBJECTS:fa_dst_unpack_cuda>
  $<TARGET_OBJECTS:fa_double_buffer_cuda>
  $<TARGET_OBJECTS:rope_global_cache_cuda>
)

target_link_libraries(generate_loop_me PRIVATE
  pybind11::module
  ${Python3_LIBRARIES}
  CUDA::cudart
  CUDA::cublas
)

set_python_module_props(generate_loop_me)

# Debug 构建时：对所有 *_me 模块统一开启可选调试/可观测性代码路径
if(CMAKE_BUILD_TYPE MATCHES "Debug")
  foreach(t gated_unary_me
            rope_me rope_search_table_me rope_global_cache_me q8_1_me mm_q4_0_q8_1_me fa_me fa_tc_me
            cpy_continue_me cpy_transpose_me
            moe_top_k_me
            moe_dispatch_me
            moe_dispatch_sota_me
            moe_combine_me
            moe_combine_sota_me
            moe_pipeline_sota_me
            moe_cuda_graph_instance_container_me
            moe_runner_me
            moe_pipeline_me
            roll_me
            rms_norm_me
            layer_norm_me
            rms_norm_fused_add_me
            linear_me
            elementwise_me
            qkv_pack_fp16_me
            fa_dst_unpack_me
            transformer_runner_me
            weight_loader_me
            vram_probe_me
            freq_probe_me
            power_probe_me
            transformer_model_me
            inference_engine_me
            generate_loop_me)
    target_compile_definitions(${t} PRIVATE MY_OPS_DEBUG=1)
  endforeach()
endif()
