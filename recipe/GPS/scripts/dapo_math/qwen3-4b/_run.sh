#!/usr/bin/env bash
set -euo pipefail

allocation_mode=${1:?allocation mode is required}
exp_suffix=${2:?experiment suffix is required}
shift 2

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
ROOT_DIR=$(cd -- "${SCRIPT_DIR}/../../../../.." && pwd)
project_name=${PROJECT_NAME:-dapo-math-17k-fixed-compression}
exp_name=${EXP_NAME:-qwen3-4b-${exp_suffix}}

max_prompt_length=${MAX_PROMPT_LENGTH:-1024}
max_response_length=${MAX_RESPONSE_LENGTH:-4096}
max_sequence_length=$((max_prompt_length + max_response_length))
logical_batch_size=${LOGICAL_BATCH_SIZE:-100}
ppo_prompt_mini_batch_size=${PPO_PROMPT_MINI_BATCH_SIZE:-16}
trainer_loggers=${TRAINER_LOGGERS:-'[console]'}
actor_max_token_len_per_gpu=${ACTOR_MAX_TOKEN_LEN_PER_GPU:-${max_sequence_length}}
log_prob_max_token_len_per_gpu=${LOG_PROB_MAX_TOKEN_LEN_PER_GPU:-${max_sequence_length}}

MODEL_PATH=${MODEL_PATH:-"${ROOT_DIR}/models/Qwen3-4B-Base"}
TRAIN_FILE=${TRAIN_FILE:-"${ROOT_DIR}/data/dapo_math_17k/train.parquet"}
TEST_FILE=${TEST_FILE:-"${ROOT_DIR}/data/math500/test.parquet"}
EMBEDDING_PATH=${EMBEDDING_PATH:-"${ROOT_DIR}/data/dapo_math_17k/qwen3_4b_base_prompt_embeddings.safetensors"}
CKPTS_DIR=${CKPTS_DIR:-"${ROOT_DIR}/ckpts/${project_name}/${exp_name}"}
TRACE_DIR=${TRACE_DIR:-"${CKPTS_DIR}/rollout_traces"}
NNODES=${NNODES:-1}
RESUME_MODE=${RESUME_MODE:-auto}

schedule_path=${SOURCE_SCHEDULE_PATH:-}
if [[ "${allocation_mode}" == "random_matched" || "${allocation_mode}" == "uniform_cost_matched" ]]; then
    : "${schedule_path:?SOURCE_SCHEDULE_PATH must point to a completed agreement_online allocation_manifest.jsonl}"
fi

allocation_args=()
if [[ -n "${schedule_path}" ]]; then
    allocation_args+=(algorithm.rollout_allocation.schedule_path="${schedule_path}")
fi

export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:False}

python3 -m recipe.GPS.main_our \
    data.train_files="${TRAIN_FILE}" \
    data.val_files="${TEST_FILE}" \
    data.prompt_key=prompt \
    data.truncation=left \
    data.max_prompt_length=${max_prompt_length} \
    data.max_response_length=${max_response_length} \
    data.gen_batch_size=${logical_batch_size} \
    data.train_batch_size=${logical_batch_size} \
    algorithm.adv_estimator=grpo \
    algorithm.use_kl_in_reward=False \
    algorithm.filter_groups.enable=False \
    algorithm.rollout_allocation.mode=${allocation_mode} \
    algorithm.rollout_allocation.min_budget=2 \
    algorithm.rollout_allocation.max_budget=8 \
    algorithm.rollout_allocation.mapping=linear \
    algorithm.rollout_allocation.rounds=3 \
    algorithm.rollout_allocation.logical_batch_size=${logical_batch_size} \
    algorithm.rollout_allocation.history_decay=0.8 \
    algorithm.rollout_allocation.coverage_threshold=0.8 \
    algorithm.rollout_allocation.equivalence_timeout_seconds=1.0 \
    algorithm.rollout_allocation.recovery_checkpoint_interval=10 \
    algorithm.rollout_allocation.trace_dir="${TRACE_DIR}" \
    algorithm.rollout_allocation.controller.embedding_path="${EMBEDDING_PATH}" \
    actor_rollout_ref.model.path="${MODEL_PATH}" \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.rollout.mode=sync \
    actor_rollout_ref.rollout.n=2 \
    actor_rollout_ref.rollout.temperature=1.0 \
    actor_rollout_ref.rollout.top_p=1.0 \
    actor_rollout_ref.rollout.top_k=-1 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.85 \
    actor_rollout_ref.rollout.enable_chunked_prefill=True \
    actor_rollout_ref.rollout.max_num_batched_tokens=${max_sequence_length} \
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True \
    actor_rollout_ref.rollout.log_prob_micro_batch_size=null \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=${log_prob_max_token_len_per_gpu} \
    actor_rollout_ref.rollout.val_kwargs.do_sample=False \
    actor_rollout_ref.rollout.val_kwargs.temperature=0 \
    actor_rollout_ref.rollout.val_kwargs.top_p=1.0 \
    actor_rollout_ref.rollout.val_kwargs.top_k=-1 \
    actor_rollout_ref.rollout.val_kwargs.n=1 \
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=${actor_max_token_len_per_gpu} \
    actor_rollout_ref.actor.ppo_mini_batch_size=${ppo_prompt_mini_batch_size} \
    actor_rollout_ref.actor.ppo_micro_batch_size=null \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.optim.lr_warmup_steps=0 \
    actor_rollout_ref.actor.optim.weight_decay=0.1 \
    actor_rollout_ref.actor.clip_ratio_low=0.2 \
    actor_rollout_ref.actor.clip_ratio_high=0.28 \
    actor_rollout_ref.actor.clip_ratio_c=10.0 \
    actor_rollout_ref.actor.entropy_coeff=0.0 \
    actor_rollout_ref.actor.grad_clip=1.0 \
    actor_rollout_ref.actor.loss_agg_mode=seq-mean-token-mean \
    actor_rollout_ref.actor.ulysses_sequence_parallel_size=1 \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.actor.fsdp_config.fsdp_size=-1 \
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True \
    actor_rollout_ref.ref.log_prob_micro_batch_size=null \
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=${log_prob_max_token_len_per_gpu} \
    actor_rollout_ref.ref.fsdp_config.param_offload=False \
    actor_rollout_ref.ref.ulysses_sequence_parallel_size=1 \
    reward_model.reward_manager=naive \
    trainer.logger="${trainer_loggers}" \
    trainer.project_name="${project_name}" \
    trainer.experiment_name="${exp_name}" \
    trainer.n_gpus_per_node=8 \
    trainer.nnodes=${NNODES} \
    trainer.val_before_train=False \
    trainer.test_freq=-1 \
    trainer.save_freq=-1 \
    trainer.total_epochs=3 \
    trainer.total_training_steps=null \
    trainer.max_train_completion_tokens=null \
    trainer.default_local_dir="${CKPTS_DIR}" \
    trainer.resume_mode=${RESUME_MODE} \
    trainer.max_actor_ckpt_to_keep=2 \
    tasksampler.ts_ratio=1 \
    tasksampler.framework=0 \
    "${allocation_args[@]}" \
    "$@"
