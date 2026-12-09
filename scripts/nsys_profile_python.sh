#!/usr/bin/env bash
# 对一条完整的 Python 命令做 nsys profile，再把带时间戳的 .nsys-rep 拷到 Windows。
#
# 这就是对着 py/run_tinyllama_22layer.py 实际跑过的那套开关：
# process-tree 采样、cuda+nvtx、cuda-memory-usage、Orin ga10b-gfxt。
# --tight-vmem 会拿掉 cuda-memory-usage 和 gpu-metrics，只留 cuda+nvtx，省统一内存。
# 没有这个选项时仍是上面那套完整开关。选项可以写在拷贝地址前面或紧跟在后面。
# 只有 SQLITE_NEED=true 时才加 --export=sqlite。sqlite 只留在本机，永远不拷到 Windows。
# 不采 osrt。sudo nsys 不带 -E，用 env 把 HOME / PYTHON / PYTHONPATH / JJ_* 传进被测进程。
#
# 用法（在 JJJetson_Ops 根目录，conda 环境是 cuda-ops）：
#   ./scripts/nsys_profile_python.sh <用户名@地址[:远程路径]> \
#     python py/run_tinyllama_22layer.py --prompt 介绍你自己 --max-new 64 --max-seq 256 --top-k 1 --seed 0
#   ./scripts/nsys_profile_python.sh --tight-vmem "$JJ_NSYS_WIN_SCP" \
#     python py/run_tinyllama_22layer.py --prompt 介绍你自己 --max-new 64 --max-seq 256 --top-k 1 --seed 0
#   SQLITE_NEED=true ./scripts/nsys_profile_python.sh <用户名@地址[:远程路径]> \
#     python py/run_tinyllama_22layer.py --prompt 介绍你自己 --max-new 64
# 拷贝目标必须写在命令行上（可紧跟在 --tight-vmem 后面）。脚本不读 .cridential.log、也不默认地址。
# 本机可以把地址放在 gitignore 的 .cridential.log，source 之后把 $JJ_NSYS_WIN_SCP 传进来。
# 只给 用户名@地址 时，远程路径是 D:nsys-space。
# 这台 Windows OpenSSH 认的是 D:nsys-space（盘符和目录名中间不要 /）。
# 终端里也可以写成 \D:\nsys-space，bash 会把反斜杠吃掉，实际送出去的就是 D:nsys-space。
# 采完后终端会问 Windows 密码，只用来 scp .nsys-rep。密码不会写进文件，也不会打到屏幕上。
set -euo pipefail

usage() {
  echo "用法: $0 [--tight-vmem] <用户名@地址[:远程路径]> [--tight-vmem] <完整的 python 命令>" >&2
  echo "例:   $0 alice@192.0.2.10 python py/run_tinyllama_22layer.py --prompt 介绍你自己 --max-new 64 --max-seq 256 --top-k 1 --seed 0" >&2
  echo "     $0 --tight-vmem \"\$JJ_NSYS_WIN_SCP\" python py/run_tinyllama_22layer.py --prompt 介绍你自己 --max-new 64 --max-seq 256 --top-k 1 --seed 0" >&2
  echo "或:   source .cridential.log && $0 \"\$JJ_NSYS_WIN_SCP\" python ..." >&2
  echo "--tight-vmem：不采 cuda-memory-usage 和 gpu-metrics，只留 --trace=cuda,nvtx。" >&2
}

OPS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${JJ_NSYS_OUT_DIR:-/home/junhui/workspace/nsys-space}"
EXPORT_SQLITE=0
if [[ "${SQLITE_NEED:-}" == "true" ]]; then
  EXPORT_SQLITE=1
fi

TIGHT_VMEM=0
while [[ $# -gt 0 && "$1" == --tight-vmem ]]; do
  TIGHT_VMEM=1
  shift
done

if [[ $# -ge 1 && "$1" == *@* ]]; then
  WIN_SCP="$1"
  shift
else
  echo "ERROR: 必须在命令行给出 Windows 拷贝目标：用户名@地址，或 用户名@地址:远程路径。" >&2
  usage
  exit 1
fi
if [[ "${WIN_SCP}" != *@*:* ]]; then
  WIN_SCP="${WIN_SCP}:D:nsys-space"
fi

while [[ $# -gt 0 && "$1" == --tight-vmem ]]; do
  TIGHT_VMEM=1
  shift
done

if [[ $# -lt 1 ]]; then
  usage
  exit 1
fi

CMD=("$@")
if [[ "${CMD[0]}" == "python" || "${CMD[0]}" == "python3" ]]; then
  USER_PYTHON="${PYTHON:-}"
  if [[ -z "${USER_PYTHON}" && -x "${HOME}/miniforge3/envs/cuda-ops/bin/python" ]]; then
    USER_PYTHON="${HOME}/miniforge3/envs/cuda-ops/bin/python"
  fi
  if [[ -z "${USER_PYTHON}" ]]; then
    USER_PYTHON="$(command -v python)"
  fi
  CMD[0]="${USER_PYTHON}"
fi

STEM="python_cmd"
for arg in "${CMD[@]}"; do
  if [[ "${arg}" == *.py ]]; then
    STEM="$(basename "${arg}" .py)"
    break
  fi
done
STEM="${STEM}_$(date +%Y%m%d_%H%M%S)"

mkdir -p "${OUT_DIR}"
OUT_PREFIX="${OUT_DIR}/${STEM}"
REP="${OUT_PREFIX}.nsys-rep"
SQL="${OUT_PREFIX}.sqlite"

cd "${OPS_DIR}"
export PYTHONPATH="${OPS_DIR}/python:${OPS_DIR}/py:${PYTHONPATH-}"

if [[ "${EXPORT_SQLITE}" -eq 1 ]]; then
  echo "nsys profile -> ${REP} ，并导出 ${SQL}"
else
  echo "nsys profile -> ${REP} （不导出 sqlite）"
fi
if [[ "${TIGHT_VMEM}" -eq 1 ]]; then
  echo "mode: tight-vmem（只采 cuda+nvtx，不开 cuda-memory-usage / gpu-metrics）"
else
  echo "mode: full（cuda+nvtx + cuda-memory-usage + gpu-metrics）"
fi
echo "cmd: ${CMD[*]}"

NSYS=(nsys)
if sudo -n nsys --version >/dev/null 2>&1; then
  NSYS=(sudo nsys)
fi

USER_PYTHON_ENV="${CMD[0]}"
ENV_FWD=(HOME="${HOME}" PYTHON="${USER_PYTHON_ENV}" PYTHONPATH="${PYTHONPATH}")
while IFS= read -r v; do
  [[ -n "${v}" ]] || continue
  ENV_FWD+=("${v}=${!v}")
done < <(compgen -v JJ_ || true)

# GPU Metrics 在 Orin 上要 root。不要 osrt，否则时间线上会多一行 ioctl。
# --tight-vmem 时不采显存账和 GPU 计数器，只留 CUDA / NVTX 时间线，减轻 host 占用。
NSYS_PROFILE_ARGS=(
  profile
  --sample=process-tree
  --cpuctxsw=process-tree
  --trace=cuda,nvtx
  --force-overwrite=true
  -o "${OUT_PREFIX}"
)
if [[ "${TIGHT_VMEM}" -eq 0 ]]; then
  NSYS_PROFILE_ARGS+=(
    --cuda-memory-usage=true
    --gpu-metrics-devices=all
    --gpu-metrics-set=ga10b-gfxt
    --gpu-metrics-frequency=10000
  )
fi
if [[ "${EXPORT_SQLITE}" -eq 1 ]]; then
  NSYS_PROFILE_ARGS+=(--export=sqlite)
fi

"${NSYS[@]}" "${NSYS_PROFILE_ARGS[@]}" \
  env "${ENV_FWD[@]}" \
  "${CMD[@]}"

if [[ ! -f "${REP}" ]]; then
  echo "ERROR: 没有生成 ${REP}" >&2
  exit 1
fi
if [[ "${EXPORT_SQLITE}" -eq 1 && ! -f "${SQL}" ]]; then
  echo "ERROR: 没有生成 ${SQL}（nsys --export=sqlite 失败）" >&2
  exit 1
fi

CHOWN_FILES=("${REP}")
if [[ "${EXPORT_SQLITE}" -eq 1 ]]; then
  CHOWN_FILES+=("${SQL}")
fi
if [[ "$(stat -c %U "${REP}")" == "root" ]]; then
  sudo chown "${USER}:${USER}" "${CHOWN_FILES[@]}"
fi

echo "OK local: ${REP}"
if [[ "${EXPORT_SQLITE}" -eq 1 ]]; then
  echo "OK local: ${SQL} （只留在本机，不拷到 Windows）"
fi
echo "接下来只把 .nsys-rep 拷到 ${WIN_SCP}"
read -r -s -p "Windows 密码: " WIN_PASS
echo
if [[ -z "${WIN_PASS}" ]]; then
  echo "密码是空的，跳过 scp。请自己拷：scp ${REP} ${WIN_SCP}" >&2
  exit 0
fi

ASKPASS="$(mktemp)"
cleanup_askpass() {
  rm -f "${ASKPASS}"
}
trap cleanup_askpass EXIT
# ssh 拉起的 askpass 不一定能看见我们的环境变量，所以用 bash %q 把密码写进
# 仅当前用户可读的临时脚本，退出时删掉。
{
  printf '%s\n' '#!/bin/sh'
  printf "printf '%%s\\n' %q\n" "${WIN_PASS}"
} > "${ASKPASS}"
unset WIN_PASS
chmod 700 "${ASKPASS}"

# 本机没有 sshpass。用 SSH_ASKPASS 把刚才读到的密码交给 scp，避免再打一遍。
DISPLAY="${DISPLAY:-:0}" SSH_ASKPASS="${ASKPASS}" SSH_ASKPASS_REQUIRE=force \
  scp "${REP}" "${WIN_SCP}"

echo "OK remote: ${WIN_SCP}$(basename "${REP}")"
