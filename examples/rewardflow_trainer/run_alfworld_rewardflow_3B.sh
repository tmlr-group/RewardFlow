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

# Prepare placeholder data; ALFWorld supplies the actual tasks.
"$python_bin" -m examples.data_preprocess.prepare \
    --mode text --train_data_size 16 --val_data_size 128

exec "$python_bin" -m verl.trainer.main_ppo \
    --config-path "$repo_root/examples/rewardflow_trainer/config" \
    --config-name alfworld_3b \
    "actor_rollout_ref.rollout.name=$engine" "$@"
