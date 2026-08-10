# GPS: Generalizable Predictive Prompt Selection


This repository contains code for **Generalizable Predictive Prompt Selection (GPS)**, a novel online prompt selection framework that designs a small generalizable prompt predictive model and crafts a principled batch acquisition strategy to steer efficient reinforcement learning (RL) post-training of Large Reasoning Models.


![GPS framework](assets/framework.png)

## 🔧 Installation

Ensure you have **CUDA ≥ 12.4**, then run:

```bash
conda create -n verl python=3.10 -y
conda activate verl
bash prepare.sh
```

This script installs all required packages and dependencies.

## 📦 Dataset Preparation

We support multiple reasoning tasks. Run the following scripts to preprocess each dataset:

```bash
# Mathematics dataset
python recipe/GPS/data_preprocess/deepscaler.py --local_dir='./data/deepscaler'

# Countdown
python recipe/GPS/data_preprocess/countdown.py --local_dir='./data/countdown3to4_20k'

python recipe/GPS/data_preprocess/countdown4.py --local_dir='./data/countdown4_20k'

python recipe/GPS/data_preprocess/merge_parquet.py --input_files ./data/countdown3to4_20k/test.parquet ./data/countdown4_20k/test.parquet --output_file ./data/countdown/test.parquet

cp ./data/countdown3to4_20k/train.parquet ./data/countdown/
```

## 📥 Download Pretrained Models

You can download models from [Hugging Face](https://huggingface.co/) as follows (example shown with DeepSeek-R1-Distill-Qwen-1.5B):

```bash
huggingface-cli download --resume-download deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B --local-dir models/DeepSeek-R1-Distill-Qwen-1.5B
```

> Tip: You can change `--local-dir` to your own model path. Be sure to match it with your training configs.

## 🚀 Training

Training scripts are located in:

```
recipe/GPS/scripts/
```

These include task-specific scripts for launching GPS and baseline methods with different backbones and datasets.

Below is an example of how to launch GPS training on the Countdown task with Qwen3-4B:


```
bash recipe/GPS/scripts/countdown/qwen3-4b/cd_verl_4b_gps.sh
```

## Fixed-Cap Agreement Rollout Compression

The Qwen3-4B experiment implements output-only agreement prediction with a
hard per-prompt cap of eight rollouts. It uses the existing checkpoint at
`models/Qwen3-4B-Base`. Download the source datasets to:

```text
data/dapo_math_17k/raw/   # BytedTsinghua-SIA/DAPO-Math-17k
data/math500/raw/         # math-ai/math500
```

Prepare a deduplicated training set, a fixed 1,000-prompt allocator development
set, and the locked Math500 test set:

```bash
python -m recipe.GPS.data_preprocess.dapo_math \
  --dapo_source ./data/dapo_math_17k/raw \
  --math500_source ./data/math500/raw \
  --output_dir ./data
```

Build the frozen prompt embedding cache once:

```bash
python -m recipe.GPS.data_preprocess.prompt_embeddings
```

Run the learned allocator, Uniform-8, and history baseline:

```bash
bash recipe/GPS/scripts/dapo_math/qwen3-4b/train_agreement_online.sh
bash recipe/GPS/scripts/dapo_math/qwen3-4b/train_uniform_8.sh
bash recipe/GPS/scripts/dapo_math/qwen3-4b/train_history_ema.sh
```

The learned run writes `rollout_traces/allocation_manifest.jsonl`. A matched
baseline refuses to start until a complete, compatible manifest is supplied:

```bash
export SOURCE_SCHEDULE_PATH=/path/to/agreement-online/rollout_traces/allocation_manifest.jsonl
bash recipe/GPS/scripts/dapo_math/qwen3-4b/train_random_matched.sh
bash recipe/GPS/scripts/dapo_math/qwen3-4b/train_uniform_cost_matched.sh
```

All methods run three complete rounds. Unused rollout capacity is recorded as
savings and is never carried to another batch. The trainer performs one Actor
optimizer step per logical batch; token micro-batches only accumulate that
step's gradient. Training logs to the console by default. Set
`TRAINER_LOGGERS='[console,wandb]'` to opt into Weights & Biases.

Aggregate controller and allocation diagnostics after a run with:

```bash
python -m recipe.GPS.analyze_agreement_traces \
  --trace_dir /path/to/rollout_traces \
  --output /path/to/agreement_report.json
```
