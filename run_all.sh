#!/usr/bin/env bash
# 一键跑完 Stage 0 的练习与检查。
#
#   conda activate llm
#   cd ~/projects/llm-stage0
#   bash run_all.sh
#
# 只使用 llm 这一个环境，不触碰任何 EEG 相关环境。
# 注意：step2/step3/step4/pytest 都依赖你自己写的 step2_sdpa_exercise.py，
#       没写完之前它们会以 NotImplementedError 退出，这是预期行为，不是环境坏了。

set -uo pipefail
cd "$(dirname "$0")"

PY="${PY:-$HOME/miniconda3/envs/llm/bin/python}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"

if [ ! -x "$PY" ]; then
  echo "找不到 python：$PY"
  echo "先执行 bash setup/setup_server.sh 创建 llm 环境"
  exit 1
fi

RC=0
step() {
  echo
  echo "############ $* ############"
  "$@"
  local rc=$?
  [ $rc -ne 0 ] && { echo "  -> exit=$rc"; RC=$rc; }
  return 0
}

echo "=== env ==="
"$PY" -c "import sys, torch, transformers; print('  python', sys.version.split()[0]); print('  torch', torch.__version__, '| cuda', torch.cuda.is_available()); print('  transformers', transformers.__version__)"
echo "  HF_ENDPOINT=$HF_ENDPOINT"

step "$PY" -m compileall -q scripts tests
step "$PY" scripts/step1_inspect_model.py
step "$PY" scripts/step2_sdpa_exercise.py
step "$PY" scripts/step3_align_multihead.py
step "$PY" scripts/step4_causality_checks.py
step "$PY" -m pytest -q tests/

echo
echo "############ 汇总 ############"
if [ $RC -eq 0 ]; then
  echo "ALL GREEN"
else
  echo "存在失败步骤，见上方 exit 码"
fi
exit $RC
