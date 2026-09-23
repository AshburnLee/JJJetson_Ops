# JJJetson_Ops

面向 Jetson Orin，把 推理场景下经过业界验证的 SOTA 推理算子落成端侧、AI 边缘计算性能优异的 CUDA 实现；正确性依托 可对拍的参考与小例，持续用测试补强覆盖。


## 1. Prerequisites
### GPU 规格

| 项 | 值 |
|:---|:---|
| 设备名 | Orin |
| 计算能力 | 8.7 |
| SM 数量 | 4 |
| SM 频率（报告值） | 1.02 GHz |
| 显存频率（报告值） | 1.02 GHz |
| 显存位宽 | 128 bit |
| 总显存 | 3.52 GiB |
| L2 Cache | 2 MiB |
| 每 block 共享内存上限 | 48 KiB |
| 每 SM 共享内存容量 | 164 KiB |
| 每 block 最大线程数 | 1024（32 warps） |
| 每 SM 最大驻留线程数 | 1536（48 warps） |
| Warp 宽度 | 32 |
| 理论峰值 DRAM 带宽（估算） | 30.4 GiB/s |
| 理论峰值 FP32（估算） | 1.04 TFLOP/s |
| 理论峰值 FP16 Tensor Core dense（估算） | 4.18 TFLOP/s |


### 软件版本

| 项 | 值 |
|:---|:---|
| 操作系统 | 5.15.148-tegra aarch64 GNU/Linux |
| CMake | 3.22.1 |
| GNU Make | 4.3 |
| nvcc | release 12.6, V12.6.68 |
| CUB | 随 CUDA |
| cuBLAS | 随 CUDA |
| pybind11 | 2.13.6 |
| GCC 编译器 | GCC 11.4.0 |
| C++ / CUDA 标准 | C++17；CUDA C++17 |
| Python | 3.12.10 |
| Conda | 25.3.0 |
| NumPy | 2.1.2 |
| PyTorch | 2.6.0+cu126 |



## 2. Build & run tests

~~~sh
# 创建 conda 环境（首次）。environment.yml 会连带装 requirements.txt 里的 pip 包。
conda env create --file environment.yml
conda activate cuda-ops

# 构建所有 op，默认是 release，
./build_all.sh
# debug mode：
./build_all.sh --debug
# 打开 NVTX（nsys 标记；默认关）
./build_all.sh --nvtx
~~~

~~~sh
# 执行正确性检测
./run_tests.sh

# 测试单个 fa kernel（共用参考实现见 tests/fa_test_common.py）
export PYTHONPATH="${PWD}/python:${PYTHONPATH}"
export DEBUG_MY_OPS=1   # 可选：test_fa_one_pass 会跑 launch_fa_debug_ml debug用
python ./tests/test_fa_two_pass.py
python ./tests/test_fa_one_pass.py
python ./tests/test_fa_one_pass_parallel.py
python ./tests/test_fa_tc.py

# kernel 基本性能, （ncu需要 sudo 权限）
export PYTHONPATH="$PWD/python"
export PROFILE_KERNEL_FROM_PYTHON=1
sudo -E env PYTHONPATH="$PYTHONPATH" $(which ncu) --section SpeedOfLight $(which python) tests/test_fa_one_pass_parallel.py

sudo -E env PYTHONPATH="$PYTHONPATH" $(which ncu) \
  --target-processes all \
  --kernel-name-base demangled \
  -k "regex:fa_kernel" \
  --section SpeedOfLight --section Occupancy --section MemoryWorkloadAnalysis \
  --section SchedulerStats --section WarpStateStats \
  --metrics dram__bytes_read.sum,dram__bytes_write.sum,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum \
  $(which python) tests/test_fa_one_pass_parallel.py > log
~~~

可用环境变量：

- python 端的debug 模式，显示更多信息：`DEBUG_MY_OPS=1`
- python 端开启制定Kernel的 profile：`PROFILE_KERNEL_FROM_PYTHON=1`

另：资源有限的机器上，`./build_all.sh --debug` 可能会导致机器卡死，只构建制定目标： `cd build && make -j3 xxx_me `


## 3. nsys profile 一条 Python 命令，并拷到 Windows

对完整的 Python 命令做 nsys 采样（和对着 22 层产品脚本实际跑过的开关相同），采完后只把 `.nsys-rep` 拷到你指定的 Windows 机器。每次执行都必须给出拷贝目标：第一个参数写 `用户名@地址`，或 `用户名@地址:远程路径`。只写 `用户名@地址` 时远程路径是 `D:nsys-space`（这台 Windows OpenSSH 认的写法；终端里写成 `\D:\nsys-space` 也可以）。

默认不导出 sqlite。只有你显式传入 `SQLITE_NEED=true` 时，才会多写一个同名、带同一时间戳的 `.sqlite`。这个 sqlite 只留在 Jetson 本机，永远不会拷到 Windows。

要时间线上的 `generate` / `prefill` / `decode` / `forward` 色块，先 `./build_all.sh --nvtx` 再采。默认编译没有这些 NVTX 色块，但仍有 CUDA kernel。

~~~sh
conda activate cuda-ops
cd /home/junhui/workspace/moe/JJJetson_Ops

# 22 层产品脚本（E0 固定命令）。把 <用户名@地址> 换成你的 Windows 账号和主机。
./scripts/nsys_profile_python.sh <用户名@地址> \
  python py/run_tinyllama_22layer.py --prompt 介绍你自己 --max-new 64 --max-seq 256 --top-k 1 --seed 0

# 需要本机 sqlite 时（仍然只拷 .nsys-rep）
SQLITE_NEED=true ./scripts/nsys_profile_python.sh <用户名@地址> \
  python py/run_tinyllama_22layer.py --prompt 介绍你自己 --max-new 64 --max-seq 256 --top-k 1 --seed 0

# 任意其它 Python 命令也可以，把 python 后面整段换掉即可
# ./scripts/nsys_profile_python.sh <用户名@地址> python tests/test_generate_loop.py
~~~

本地报告写在 `/home/junhui/workspace/nsys-space/<脚本名>_<时间>.nsys-rep`。`SQLITE_NEED=true` 时旁边会多一个同名 `.sqlite`，但 scp 只带 `.nsys-rep`。Windows 目标必须当场给出，没有默认主机；也可以先 `export JJ_NSYS_WIN_SCP=<用户名@地址[:远程路径]>`，这时命令行第一个参数就是 python 命令。


# Github Action

GitHub 托管 ubuntu 实例没有 GPU 环境，当前请确保 `run_tests.sh` 在本地通过。
