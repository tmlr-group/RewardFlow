#!/usr/bin/env bash
set -euo pipefail

repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$repo_root"
python_bin=${PYTHON:-python3}
engine=vllm
if [[ $# -gt 0 && "$1" != *=* && "$1" != -* ]]; then
    engine=$1
    shift
fi

# Prepare the same 16/128 placeholder rows as the historical run. ALFWorld
# supplies the actual tasks; the resolved training protocol is frozen below.
"$python_bin" -m examples.data_preprocess.prepare \
    --mode text --train_data_size 16 --val_data_size 128

exec "$python_bin" -m verl.trainer.main_ppo \
    --config-path "$repo_root/examples/rewardflow_trainer/config" \
    --config-name alfworld_3b \
    "actor_rollout_ref.rollout.name=$engine" "$@"
