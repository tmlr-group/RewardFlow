#!/usr/bin/env bash
set -euo pipefail

: "${REWARDFLOW_EVAL_CHECKPOINT:?Set this to the complete global_step_150 checkpoint directory}"
launcher=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/run_alfworld_rewardflow_3B.sh
log_dir=${REWARDFLOW_EVAL_LOG_DIR:-logs/alfworld_3b_eval}
mkdir -p "$log_dir"

for seed in 0 1 2; do
    bash "$launcher" "$@" \
        "env.seed=$seed" \
        trainer.val_only=True \
        trainer.val_before_train=True \
        trainer.resume_mode=resume_path \
        "trainer.resume_from_path=$REWARDFLOW_EVAL_CHECKPOINT" \
        "trainer.experiment_name=rewardflow_alfworld_eval_seed$seed" \
        2>&1 | tee "$log_dir/seed_$seed.log"
done
