#!/usr/bin/env bash
# M9 正式训练（DPPO）。在 tmux 里启动，不用 nohup。
# 仓库根由脚本位置推出，不写绝对路径。中断后执行同一条命令：
# 若 OUT/ckpt_last.pt 已在，则自动 --resume 续训，否则从 M6 BC 开始。
#
#   tmux new -d -s m9formal 'bash scripts/m9_train_formal.sh'
#
# 环境变量：
#   OUT        训练目录，必须在 outputs/m9/ 下。
#              不设 SEED 时默认 outputs/m9/train_formal；设了 SEED=N 且没给 OUT 时
#              默认 outputs/m9/train_formal_sN。调用者给了 OUT 则用调用者的。
#   CONFIG     配置（默认 configs/m9_dppo_formal.yaml）
#   CONDA_ENV  conda 环境名（默认 AIControl）
#   STOP_AFTER 传给 --stop-after，供服务器自检（可选）
#   SMOKE      为 1 时加 --smoke，输出改到 outputs/m9/smoke_server，不使用 OUT
#   SEED       非负整数。不设则不传 --seed（配置里的种子，服务器上种子 0 的续训靠这个）。
#              设了则传 --seed N。非法值直接退出。
#
# 另一个种子：
#   tmux new -d -s m9s3 'SEED=3 bash scripts/m9_train_formal.sh'
# 冒烟：
#   tmux new -d -s m9smoke 'SMOKE=1 bash scripts/m9_train_formal.sh'
# 冒烟某个种子：
#   tmux new -d -s m9smoke3 'SEED=3 SMOKE=1 bash scripts/m9_train_formal.sh'
# 服务器自检（正式超参，只跑若干次迭代）：
#   tmux new -d -s m9check 'STOP_AFTER=2 bash scripts/m9_train_formal.sh'

set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT" || exit 1

CONFIG="${CONFIG:-configs/m9_dppo_formal.yaml}"
CONDA_ENV="${CONDA_ENV:-AIControl}"
SMOKE="${SMOKE:-0}"

# Unset keeps the config seed and the original default directory.
# A set value must be a non-negative integer, including 0, which is not the same as unset.
if [ -n "${SEED+x}" ]; then
  if ! [[ "$SEED" =~ ^[0-9]+$ ]]; then
    echo "error: SEED must be a non-negative integer, got: ${SEED}" >&2
    exit 1
  fi
  SEED=$((10#$SEED))
fi

if [ -z "${OUT:-}" ]; then
  if [ -n "${SEED+x}" ]; then
    OUT="outputs/m9/train_formal_s${SEED}"
  else
    OUT="outputs/m9/train_formal"
  fi
fi
if [ "$SMOKE" = "1" ]; then
  OUT="outputs/m9/smoke_server"
fi
OUT="${OUT%/}"

if [ -z "$OUT" ]; then
  echo "error: OUT is empty" >&2
  exit 1
fi

if [[ "$OUT" = /* ]]; then
  abs_out="$(realpath -m "$OUT")" || exit 1
else
  abs_out="$(realpath -m "$ROOT/$OUT")" || exit 1
fi
allowed="$(realpath -m "$ROOT/outputs/m9")" || exit 1
case "$abs_out" in
  "$allowed"|"$allowed"/*) ;;
  *)
    echo "error: OUT must be under outputs/m9: $abs_out" >&2
    exit 1
    ;;
esac

LOG="$(dirname "$OUT")/$(basename "$OUT")_stdout.log"
mkdir -p "$(dirname "$LOG")" || exit 1
export MUJOCO_GL=egl

set +e
{
  set -euo pipefail
  echo "repo $ROOT"
  echo "OUT $OUT"
  echo "OUT resolved $abs_out"
  echo "CONFIG $CONFIG"
  echo "CONDA_ENV $CONDA_ENV"
  echo "SMOKE $SMOKE"
  if [ -n "${SEED+x}" ]; then
    echo "SEED $SEED"
  else
    echo "SEED unset"
  fi
  echo "MUJOCO_GL $MUJOCO_GL"

  conda run -n "$CONDA_ENV" --no-capture-output python -c '
import sys
from pathlib import Path

import yaml

from aloha_pp.dppo.trainer import assert_m9_output
from aloha_pp.robot import repo_root

root = repo_root()
out = Path(sys.argv[1])
config = Path(sys.argv[2])
if not out.is_absolute():
    out = root / out
if not config.is_absolute():
    config = root / config
if not config.is_file():
    raise SystemExit(f"config not found: {config}")
assert_m9_output(out, root)
with config.open(encoding="utf-8") as handle:
    cfg = yaml.safe_load(handle)
bc = Path(cfg["bc_checkpoint"])
if not bc.is_absolute():
    bc = root / bc
if not bc.is_file():
    raise SystemExit(f"M6 checkpoint not found: {bc}")
print(f"OUT ok {out.resolve()}")
print(f"M6 checkpoint {bc}")
' "$OUT" "$CONFIG" || exit 1

  if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "error: nvidia-smi is not available" >&2
    exit 1
  fi
  echo "nvidia-smi:"
  nvidia-smi || {
    echo "error: nvidia-smi failed" >&2
    exit 1
  }

  head_rev="$(git rev-parse HEAD)" || {
    echo "error: git rev-parse HEAD failed" >&2
    exit 1
  }
  porcelain="$(git status --porcelain)" || {
    echo "error: git status --porcelain failed" >&2
    exit 1
  }
  echo "git rev-parse HEAD: $head_rev"
  echo "git status --porcelain:"
  printf '%s\n' "$porcelain"
  if [ -n "$porcelain" ]; then
    echo "**********************************************************************"
    echo "WARNING: git working tree is dirty. Training continues."
    echo "WARNING: a server checkout should be clean before the formal run."
    echo "**********************************************************************"
  fi

  if [ -n "${M9_SNAPSHOT_MIN_VAL_SUCCESS+x}" ]; then
    echo "WARNING: M9_SNAPSHOT_MIN_VAL_SUCCESS is set to '${M9_SNAPSHOT_MIN_VAL_SUCCESS-}'; unsetting it. The snapshot threshold comes from the config."
    unset M9_SNAPSHOT_MIN_VAL_SUCCESS
  fi

  cmd=(
    conda run -n "$CONDA_ENV" --no-capture-output
    python -u scripts/m9_train.py
    --config "$CONFIG"
    --out "$OUT"
  )
  if [ -n "${SEED+x}" ]; then
    cmd+=(--seed "$SEED")
  fi
  if [ -f "$OUT/ckpt_last.pt" ]; then
    cmd+=(--resume "$OUT/ckpt_last.pt")
    echo "resume $OUT/ckpt_last.pt"
  else
    echo "no $OUT/ckpt_last.pt; start from BC"
  fi
  if [ "$SMOKE" = "1" ]; then
    cmd+=(--smoke)
  fi
  if [ -n "${STOP_AFTER:-}" ]; then
    cmd+=(--stop-after "$STOP_AFTER")
  fi
  printf 'command:'
  printf ' %q' "${cmd[@]}"
  printf '\n'
  "${cmd[@]}"
} 2>&1 | tee -a "$LOG"
status=${PIPESTATUS[0]}
exit "$status"
