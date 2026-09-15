#!/usr/bin/env bash
# Stage 0 环境复现（在 Lab-Server 上执行）。
#
# 设计约束：绝不改动 EEG 相关的 conda 环境
#   evobrain / GNNEx / GCNGRU* / MNE_make / baseline
# 只创建并操作独立环境 llm。
#
# 用法：
#   bash setup/setup_server.sh
#
# 幂等：已存在 llm 时跳过创建。

set -euo pipefail

CONDA_ROOT="${HOME}/miniconda3"
ENV_NAME="llm"
BASE_ENV="evobrain"        # 仅作为 clone 来源，只读
ENV_DIR="${CONDA_ROOT}/envs/${ENV_NAME}"
PY="${ENV_DIR}/bin/python"
TUNA="https://pypi.tuna.tsinghua.edu.cn/simple"
HF_MIRROR="https://hf-mirror.com"

export PATH="${CONDA_ROOT}/bin:${PATH}"

echo "=== 0) 前置检查 ==="
[ -x "${CONDA_ROOT}/bin/conda" ] || { echo "找不到 conda: ${CONDA_ROOT}/bin/conda"; exit 1; }
[ -d "${CONDA_ROOT}/envs/${BASE_ENV}" ] || { echo "找不到 clone 源环境: ${BASE_ENV}"; exit 1; }
echo "conda    : $(command -v conda)"
echo "base env : ${CONDA_ROOT}/envs/${BASE_ENV}"
df -h "${HOME}" | tail -1

echo
echo "=== 1) 创建独立环境（clone，避免重新下载 torch）==="
if [ -d "${ENV_DIR}" ]; then
  echo "已存在 ${ENV_DIR}，跳过 clone（如需重建请先 conda env remove -n ${ENV_NAME}）"
else
  conda create -n "${ENV_NAME}" --clone "${BASE_ENV}" -y
fi

echo
echo "=== 2) 注入 HF 镜像（env 级，不改 ~/.bashrc）==="
mkdir -p "${ENV_DIR}/etc/conda/activate.d" "${ENV_DIR}/etc/conda/deactivate.d"
cat > "${ENV_DIR}/etc/conda/activate.d/00-hf-mirror.sh" <<EOF
export HF_ENDPOINT=${HF_MIRROR}
export HF_HUB_ENABLE_HF_TRANSFER=0
export TOKENIZERS_PARALLELISM=false
EOF
cat > "${ENV_DIR}/etc/conda/deactivate.d/00-hf-mirror.sh" <<'EOF'
unset HF_ENDPOINT
unset HF_HUB_ENABLE_HF_TRANSFER
unset TOKENIZERS_PARALLELISM
EOF

echo
echo "=== 3) 升级依赖（只作用于 ${ENV_NAME}）==="
"${PY}" -m pip install -q -U --index-url "${TUNA}" transformers datasets accelerate pytest

echo
echo "=== 4) 校验 ==="
"${PY}" - <<'PYEOF'
import sys, torch, transformers, datasets, accelerate
print("python      ", sys.version.split()[0])
print("torch       ", torch.__version__, "| cuda_available", torch.cuda.is_available())
print("transformers", transformers.__version__)
print("datasets    ", datasets.__version__)
print("accelerate  ", accelerate.__version__)
PYEOF

echo
echo "=== 5) 确认 EEG 环境未被波及（源环境 mtime 不应是今天）==="
for e in "${BASE_ENV}" GNNEx GCNGRU; do
  p="${CONDA_ROOT}/envs/${e}/lib/python3.10/site-packages/transformers/__init__.py"
  [ -f "${p}" ] && stat -c '  %n  mtime=%y' "${p}"
done

echo
echo "完成。后续使用："
echo "  conda activate ${ENV_NAME}"
echo "  cd ~/projects/llm-stage0 && pytest -q tests/"
