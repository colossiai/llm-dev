#!/usr/bin/env bash
# 用 exercises 的虚拟环境运行本目录下的脚本。
# 用法:
#   ./run.sh 05_residual_gradient.py
#   ./run.sh                # 不带参数:列出可运行的脚本
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT="$DIR/../../../exercises"

if [ $# -eq 0 ]; then
  echo "用法: ./run.sh <脚本名> [参数...]"
  echo "可运行的脚本:"
  (cd "$DIR" && ls *.py | sed 's/^/  /')
  exit 1
fi

cd "$DIR"
exec uv run --project "$PROJECT" python "$@"
