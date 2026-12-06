<h3 align="center">
<b>RewardFlow: Can Action-Level Reward Be Estimated from<br>State-Graph Topology in Agentic RL?</b><br>
<b>NeurIPS 2026</b>
</h3>

<p align="center">
Xiao Feng · Bo Han · Zhanke Zhou · Jiaqi Fan · Jiangchao Yao · Ka Ho Li · Dahai Yu · Michael Kwok-Po Ng
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2603.18859"><img src="https://img.shields.io/badge/arXiv-Paper-red?style=flat-square&logo=arxiv" alt="RewardFlow paper"></a>
  &nbsp;
  <a href="https://github.com/tmlr-group/RewardFlow"><img src="https://img.shields.io/badge/GitHub-RewardFlow-181717?style=flat-square&logo=github" alt="RewardFlow project"></a>
  &nbsp;
  <a href="./LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-blue.svg?style=flat-square" alt="License"></a>
  &nbsp;
  <a href="https://github.com/tmlr-group/RewardFlow/issues"><img src="https://img.shields.io/github/issues/tmlr-group/RewardFlow?style=flat-square&color=green" alt="GitHub issues"></a>
  &nbsp;
  <a href="https://github.com/tmlr-group/RewardFlow/stargazers"><img src="https://img.shields.io/github/stars/tmlr-group/RewardFlow?style=social" alt="Repo stars"></a>
</p>

**RewardFlow** estimates action-level rewards from the topology of a state graph
built from sampled trajectories. Shared states connect observed transitions
across trajectories, allowing an action to benefit from paths to success found
in other trajectories. The resulting action-level advantages complement
trajectory-level advantages during policy optimization, without a learned
process reward model or manual action-level annotations.

# News



# Quick Feature Summary

| Component | RewardFlow |
| --- | --- |
| Reward estimation | Shared state graphs connect sampled trajectories for the same task |
| Propagation | Backward reward propagation from observed successful states |
| Policy optimization | Action-level advantages complement trajectory-level advantages |
| Benchmarks | ALFWorld, WebShop, Sokoban and search tasks |
| Reference reproduction | Qwen2.5-3B-Instruct on ALFWorld, 150 updates |

# Table of Contents

- [RewardFlow Overview](#rewardflow-overview)
- [Results](#results)
- [Installation](#installation)
  - [Install RewardFlow](#install-rewardflow)
  - [Install Supported Environments](#install-supported-environments)
    - [1. ALFWorld](#1-alfworld)
    - [2. WebShop](#2-webshop)
    - [3. Search](#3-search)
    - [4. Sokoban](#4-sokoban)
- [Run Examples](#run-examples)
  - [RL Training](#rl-training)
  - [Evaluate the step-150 checkpoint](#evaluate-the-step-150-checkpoint)
- [FAQ](#faq)
- [Contributing](#contributing)
- [Acknowledgement](#acknowledgement)
- [Citation](#citation)
- [Star History](#star-history)

# RewardFlow Overview

<p align="center">
  <img src="./docs/rewardflow/rewardflow_overview.png" width="100%" alt="RewardFlow state graph and action-level reward estimation">
</p>

### Collaborative reward estimation across trajectories

Sampled trajectories for the same task share a state graph. Task-specific state
representations identify meeting points, allowing observed paths from different
trajectories to contribute to an action's reward estimate.

Code: [state preprocessing](agent_system/environments/env_manager.py),
[state grouping and graph construction](agent_system/multi_turn_rollout/utils.py).

### Reward propagation from observed success

RewardFlow propagates a signal backward from successful states and assigns
potentials to states along the graph. The default decay rule gives higher
potentials to states closer to observed success. Action-level rewards use the
change in potential across a transition:

$$\widetilde r_t = \Phi(s_{t+1}) - \Phi(s_t).$$

Code: [propagation](rewardflow/propagation.py),
[action-reward computation](rewardflow/core_rewardflow.py).

### Complementary action-level and trajectory-level advantages

Actions are compared at shared states, while terminal outcomes provide
trajectory-level supervision. The two advantages are combined for PPO-style
policy updates. Collaboration refers to reward estimation across trajectories;
complementarity refers to the two optimization signals.

Code: [advantage estimation](rewardflow/core_rewardflow.py),
[training loop](verl/trainer/ppo/ray_trainer.py).

# Results

The recovered ALFWorld-3B checkpoint evaluations report:

| Method | ALFWorld success |
| --- | --- |
| GiGPO | 75.2% ± 1.6% |
| RewardFlow | **82.8% ± 0.7%** |

These are historical results from one training seed per method. The variation
is the population standard deviation across inference seeds 0, 1 and 2, each
evaluated on 128 tasks. The recorded discounts are 0.95 for GiGPO and 0.9 for
RewardFlow; this table is not a same-estimator or same-preprocessing ablation.
No new training result is implied by preparing this release.





Verify source identity and run the lightweight release checks without loading
a model or starting training:



# Installation

## Install RewardFlow

Use a CUDA-equipped Linux machine. From the root of this checkout:

```bash
conda create -n rewardflow python=3.12 -y
conda activate rewardflow
pip install -e ".[vllm]" networkx
pip install flash-attn --no-build-isolation
```

The editable installation uses the dependency ranges in [setup.py](setup.py).
Choose PyTorch and FlashAttention builds compatible with your CUDA installation.
An exact package lock for the historical training environment is unavailable;
the [reproduction notes](examples/rewardflow_trainer/config/README.md) record that limitation.
These instructions have not been validated by a new GPU training run.

## Install Supported Environments

> ⚠️ **Important:**
To run an agent in any of these environments, you must first install and configure the corresponding environment. We strongly recommend installing ***each environment in its own dedicated conda environment*** to avoid potential package version conflicts.

### 1. ALFWorld

Install with pip:
```bash
pip3 install gymnasium==0.29.1
pip3 install stable-baselines3==2.6.0
pip install alfworld
```

Download PDDL & Game files and pre-trained MaskRCNN detector (will be stored in `~/.cache/alfworld/`):
```bash
alfworld-download -f
```

Use `--extra` to download pre-trained checkpoints and seq2seq data.

Play a Textworld game:
```bash
alfworld-play-tw
```
---

### 2. WebShop

WebShop requires Python <=3.10, so begin by creating a new `rewardflow-webshop` environment
```bash
conda create -n rewardflow-webshop python==3.10 -y
conda activate rewardflow-webshop
```

Install WebShop
```bash
cd ./agent_system/environments/env_package/webshop/webshop
./setup.sh -d all
```

Note: If you encounter issues with gdown, you may need to visit `https://drive.google.com/`, get your Google Drive cookie, and paste it into `.cache/gdown/cookies.txt`.
Or you may need to manually download the files.

After WebShop is installed, return to the repository root and install the
training dependencies using the **Install RewardFlow** instructions in the
Python-compatible environment selected for this recipe. The WebShop recipe
requires a separate dependency compatibility check; the ALFWorld reproduction
profile does not establish its performance or environment compatibility.

---

### 3. Search

```bash
cd ./agent_system/environments/env_package/search/third_party
pip install -e .
pip install gym==0.26.2
```

Prepare dataset (data will be saved at `~/data/searchR1_processed_direct`):
```bash
cd repo_root/
python examples/data_preprocess/preprocess_search_r1_dataset.py
```


Since faiss-gpu is not available via pip, we setup a separate conda environment for the local retrieval server. Running this server will use around 6GB of GPU memory per GPU, so make sure to account for this in your training run configuration. Build Retriever environments:
```bash
# Create and activate the retriever environment with Python 3.10

conda create -n retriever python=3.10 -y
conda activate retriever

# Install PyTorch (with GPU support) and related libraries

conda install numpy==1.26.4 # needed to stop incompatible version of numpy from being installed via pip
pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124

# Install other Python packages

pip install transformers datasets pyserini huggingface_hub

# Install the GPU version of faiss

conda install faiss-gpu==1.8.0 -c pytorch -c nvidia -y

# Install the API service framework

pip install uvicorn fastapi
```

Download the index:
```bash
conda activate retriever

local_dir=/path/to/data/searchR1
python examples/search/searchr1_download.py --local_dir $local_dir
cat $local_dir/part_* > $local_dir/e5_Flat.index
gzip -d $local_dir/wiki-18.jsonl.gz
```

Set `save_path` in [retrieval_launch.sh](examples/search/retriever/retrieval_launch.sh)
to the index directory before launching; the historical script contains a
machine-specific default.

Start the local flat e5 retrieval server:
```bash
conda activate retriever

# redirect the output to a file to avoid cluttering the terminal

# we have observed outputting to the terminal causing spikes in server response times

bash examples/search/retriever/retrieval_launch.sh > retrieval_server.log
```

### 4. Sokoban

```bash
pip install matplotlib
pip install gym==0.26.2
pip install gym_sokoban==0.0.6
```
---

# Run Examples

## RL Training

RewardFlow training scripts are in [examples/rewardflow_trainer/](examples/rewardflow_trainer/).

The reference entry point uses Qwen2.5-3B-Instruct with the recovered training
protocol. It prepares the placeholder data files before starting training;
ALFWorld supplies the actual tasks.

```bash
export CUDA_VISIBLE_DEVICES=0,1
bash examples/rewardflow_trainer/run_alfworld.sh
```

| Setting | Reference value |
| --- | --- |
| Policy | Qwen2.5-3B-Instruct |
| Training seed | 0 |
| Training tasks per batch / trajectories per task | 16 / 8 |
| Maximum environment steps per trajectory | 50 |
| Optimizer updates | 150 |
| Discount / propagation | 0.9 / decay |
| Learning rate | 1e-6 |
| GPUs / tensor parallelism | 2 / 2 |

The full configuration is [alfworld_3b.yaml](examples/rewardflow_trainer/config/alfworld_3b.yaml).
Hydra overrides are forwarded to the trainer, for example to select an output path:

```bash
bash examples/rewardflow_trainer/run_alfworld.sh \
  trainer.default_local_dir=/path/to/checkpoints/rewardflow
```

Set `PYTHON=/path/to/environment/bin/python` to use a specific interpreter.
Changes to scientific settings require a separate comparison before claiming
reproduction of the reference result.

### Other environments

The paper studies ALFWorld, WebShop, Sokoban and search tasks. Other historical
RewardFlow entry points are retained, but have not been newly performance-validated:

```bash
bash examples/rewardflow_trainer/run_webshop.sh
bash examples/rewardflow_trainer/run_sokoban.sh
bash examples/rewardflow_trainer/run_search.sh
```

## Evaluate the step-150 checkpoint

```bash
export REWARDFLOW_EVAL_CHECKPOINT=/path/to/global_step_150
bash examples/rewardflow_trainer/eval_alfworld.sh
```

This evaluates inference seeds 0, 1 and 2 on `eval_in_distribution`, using 128
tasks, one sampled trajectory per task and temperature 0.4. It performs
validation only and saves a separate console log for each seed.

# FAQ

## Where are the prompts and interaction history defined?

Task prompts are in [agent_system/environments/prompts/](agent_system/environments/prompts/).
Interaction history is managed by [memory.py](agent_system/memory/memory.py)
and assembled in [env_manager.py](agent_system/environments/env_manager.py).
Changing prompts, memory or state representations changes the training protocol;
keep the reference settings when reproducing the historical result.

## Why does the ALFWorld launcher prepare placeholder data?

ALFWorld supplies task instructions and observations through the environment.
The launcher prepares the text-modality placeholder files expected by the trainer.
The reference profile uses 16 training rows and 128 validation rows. Search tasks
instead use the [processed task dataset](examples/data_preprocess/preprocess_search_r1_dataset.py).

## Which configuration should I use for reproduction?



# Contributing

We welcome contributions to RewardFlow. Please open an [issue](https://github.com/tmlr-group/RewardFlow/issues) or submit a pull request. For questions, contact [Xiao Feng](mailto:contributor-066@users.noreply.github.com).

# Acknowledgement

RewardFlow is built on [verl-agent](https://github.com/langfengQ/verl-agent).

# Citation

If you find RewardFlow useful, please cite our paper:

```bibtex
@inproceedings{feng2026rewardflow,
  title={RewardFlow: Can Action-Level Reward Be Estimated from State-Graph Topology in Agentic RL?},
  author={Xiao Feng and Bo Han and Zhanke Zhou and Jiaqi Fan and Jiangchao Yao and Ka Ho Li and Dahai Yu and Michael Kwok-Po Ng},
  booktitle={Advances in Neural Information Processing Systems},
  year={2026},
  url={https://arxiv.org/abs/2603.18859}
}
```

# Star History

[![Star History Chart](https://api.star-history.com/svg?repos=tmlr-group/RewardFlow&type=Date)](https://www.star-history.com/#tmlr-group/RewardFlow&Date)
