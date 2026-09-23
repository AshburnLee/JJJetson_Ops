#!/usr/bin/env bash
set -euo pipefail
set -x

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${ROOT_DIR}/build"

mkdir -p "${BUILD_DIR}"
cd "${ROOT_DIR}"

BUILD_TYPE="Release"
ENABLE_NVTX="OFF"
for arg in "$@"; do
  case "${arg}" in
    --debug) BUILD_TYPE="Debug" ;;
    --nvtx) ENABLE_NVTX="ON" ;;
    *)
      echo "ERROR: unknown option: ${arg}" >&2
      echo "Usage: $0 [--debug] [--nvtx]" >&2
      exit 1
      ;;
  esac
done
# Unix Makefile 实际认的是配置时的 CMAKE_BUILD_TYPE。--config 给多配置生成器用，
# 这里跟着 BUILD_TYPE 传，这样 ./build_all.sh --debug 不会被写死成 Release。
cmake -S . -B build -DCMAKE_BUILD_TYPE="${BUILD_TYPE}" -DENABLE_NVTX="${ENABLE_NVTX}"
cmake --build build --config="${BUILD_TYPE}" --parallel "$(( $(nproc) - 2 ))"

echo "Done building. Python extensions are in: ${ROOT_DIR}/python"
