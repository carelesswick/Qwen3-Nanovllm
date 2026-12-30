#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
runtime_dir=/data1/liyifan/vllm-learning
model_dir=/data1/liyifan/模型

# 容器内的交互式 Bash 会读取 ~/.bashrc，其中的 Conda 初始化会自动激活 base。
export APPTAINERENV_CONDA_AUTO_ACTIVATE_BASE=false
export APPTAINERENV_VIRTUAL_ENV="$runtime_dir/.venv"
export APPTAINERENV_PYTHONPATH="$PWD:$HOME/.cache/nano-vllm/apptainer/deps${APPTAINERENV_PYTHONPATH:+:$APPTAINERENV_PYTHONPATH}"
export APPTAINER_BIND="${APPTAINER_BIND:-$model_dir:$model_dir:ro}"

if (( $# == 0 )); then
    set -- bash
fi
exec bash "$runtime_dir/run.sh" "$@"
