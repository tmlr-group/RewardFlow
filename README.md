<h3 align="center">
<b>[NeurIPS 2026] RewardFlow: Can Action-Level Reward Be Estimated from<br>State-Graph Topology in Agentic RL?</b>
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
  &nbsp;
  <a href="#-alpha-systems"><img src="https://img.shields.io/badge/Alpha-Systems-405B78?style=flat-square" alt="Alpha Systems"></a>
</p>

**RewardFlow** estimates action-level rewards from the topology of a state graph
built from sampled trajectories. Shared states connect observed transitions
across trajectories, allowing an action to benefit from paths to success found
in other trajectories. The resulting action-level advantages complement
trajectory-level advantages during policy optimization, without a learned
process reward model or manual action-level annotations.

# News

- **[2026] RewardFlow accepted at NeurIPS 2026!** See the [paper](https://arxiv.org/abs/2603.18859).

# Quick Feature Summary

| Component | RewardFlow |
| --- | --- |
| Reward estimation | Shared state graphs connect sampled trajectories for the same task |
| Propagation | Backward reward propagation from observed successful states |
| Policy optimization | Action-level advantages complement trajectory-level advantages |
| Benchmarks | ALFWorld, WebShop, Sokoban and search tasks |
| Example configuration | Qwen2.5-3B-Instruct on ALFWorld, 150 updates |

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
  - [Evaluate the trained model](#evaluate-the-trained-model)
- [Contributing](#contributing)
- [Alpha Systems](#-alpha-systems)
- [Acknowledgement](#acknowledgement)
- [Citation](#citation)

# RewardFlow Overview

<p align="center">
  <img src="./docs/rewardflow/rewardflow_overview.png" width="100%" alt="RewardFlow paper overview: graph-based reward estimation and complementary action-level and trajectory-level advantages">
</p>

### Collaborative reward estimation across trajectories

Sampled trajectories for the same task share a state graph. Task-specific state
representations identify meeting points, allowing observed paths from different
trajectories to contribute to an action's reward estimate.

Code: [state preprocessing](agent_system/environments/env_manager.py#L296-L434),
[state grouping and graph construction](rewardflow/core_rewardflow.py#L325-L362).

### Reward propagation from observed success

RewardFlow propagates a signal backward from successful states and assigns
potentials to states along the graph. The default decay rule gives higher
potentials to states closer to observed success. Action-level rewards use the
change in potential across a transition:

$$\widetilde r_t = \Phi(s_{t+1}) - \Phi(s_t).$$

Code: [propagation](rewardflow/propagation.py#L4-L30),
[action-reward computation](rewardflow/core_rewardflow.py#L390-L431).

### Complementary action-level and trajectory-level advantages

Actions are compared at shared states, while terminal outcomes provide
trajectory-level supervision. The two advantages are combined for PPO-style
policy updates. Collaboration refers to reward estimation across trajectories;
complementarity refers to the two optimization signals.

Code: [advantage estimation](rewardflow/core_rewardflow.py#L89-L119),
[training loop](verl/trainer/ppo/ray_trainer.py#L1368-L1408).

# Results

Results reported in the [paper](https://arxiv.org/abs/2603.18859):

| Algorithm | Task | Model | Success Rate | Training Log |
| --- | --- | --- | --- | --- |
| RewardFlow | ALFWorld | Qwen2.5-1.5B-Instruct | 62.8% ± 1.8% | [![W&B](https://img.shields.io/badge/W%26B-view-FFBE00?logo=wandb)](https://forge.coreweave.com/wandb/TMARS/rewardflow_neurips2026_main_logs_20261206/reports/Training-Logs-on-ALFWorld-%281.5B%29--VmlldzoxODQxNTAyOA==?accessToken=4hcuze7eqzgufrwtkviy4oovjbttsbl0ua0qikmwvb6uemrelzfwv2g0zil2xs2k) |
| RewardFlow | ALFWorld | Qwen2.5-3B-Instruct | 75.5% ± 3.2% | [![W&B](https://img.shields.io/badge/W%26B-view-FFBE00?logo=wandb)](https://forge.coreweave.com/wandb/TMARS/rewardflow_neurips2026_main_logs_20261206/reports/Training-Logs-on-ALFWorld-%283B%29--VmlldzoxODQxNTAyOQ==?accessToken=mhipj7ax4qhgnve3gbtx3p69lhc36ucex6j9ghuvj1ryuc9u3yohm9lt56xxjb2q) |
| RewardFlow | ALFWorld | Qwen2.5-7B-Instruct | 84.6% ± 4.5% | [![W&B](https://img.shields.io/badge/W%26B-view-FFBE00?logo=wandb)](https://forge.coreweave.com/wandb/TMARS/rewardflow_neurips2026_main_logs_20261206/reports/Training-Logs-on-ALFWorld-%287B%29--VmlldzoxODQxNTAzMA==?accessToken=a2zdjj11fmhmyxemtcnnfnm7amktika2irfdlq7qozh1ylxc94qk8q6gv95tvr5e) |
| RewardFlow | WebShop | Qwen2.5-1.5B-Instruct | 66.4% ± 5.9% | [![W&B](https://img.shields.io/badge/W%26B-view-FFBE00?logo=wandb)](https://forge.coreweave.com/wandb/TMARS/rewardflow_neurips2026_main_logs_20261206/reports/Training-Logs-on-WebShop-%281.5B%29--VmlldzoxODQxNTAzMQ==?accessToken=ycudbumtl9fc94btcyckxpsp1oh0oolj832ikzb0c63mv8p193y9tjzi1rtx5yy4) |
| RewardFlow | WebShop | Qwen2.5-3B-Instruct | 62.7% ± 3.2% | [![W&B](https://img.shields.io/badge/W%26B-view-FFBE00?logo=wandb)](https://forge.coreweave.com/wandb/TMARS/rewardflow_neurips2026_main_logs_20261206/reports/Training-Logs-on-WebShop-%283B%29--VmlldzoxODQxNTAzMg==?accessToken=gd39o08zi9zai9txfqp83ywcq7dupjth8fj5qjh062z6oexfolla99q773z0gj2k) |
| RewardFlow | WebShop | Qwen2.5-7B-Instruct | 74.7% ± 3.0% | [![W&B](https://img.shields.io/badge/W%26B-view-FFBE00?logo=wandb)](https://forge.coreweave.com/wandb/TMARS/rewardflow_neurips2026_main_logs_20261206/reports/Training-Logs-on-WebShop-%287B%29--VmlldzoxODQxNTAzMw==?accessToken=j97mx3123tjy9ljt3c97zdmbjh6f0tkz8957oo50tq9ld3lq93yg20zfmt047xoe) |
| RewardFlow | Sokoban [6x6] | Qwen2.5-VL-3B-Instruct | 49.5% ± 1.2% | [![W&B](https://img.shields.io/badge/W%26B-view-FFBE00?logo=wandb)](https://forge.coreweave.com/wandb/TMARS/rewardflow_neurips2026_main_logs_20261206/reports/Training-Logs-on-Sokoban-%283B%29--VmlldzoxODQxNTAzNg==?accessToken=hj488ej9iiumo03bcthqioglez2nwhcilg5h1ts9gxglyc10psc4nyjxf00li6jy) |
| RewardFlow | Sokoban [6x6] | Qwen2.5-VL-7B-Instruct | 67.4% ± 4.5% | [![W&B](https://img.shields.io/badge/W%26B-view-FFBE00?logo=wandb)](https://forge.coreweave.com/wandb/TMARS/rewardflow_neurips2026_main_logs_20261206/reports/Training-Logs-on-Sokoban-%287B%29--VmlldzoxODQxNTAzOA==?accessToken=yrz5arien8rstf7z95t82pzey85svz6w3najaa1nsyqrdhew5odwhjchtigcovet) |
| RewardFlow | Search (7 datasets) | Qwen2.5-3B-Instruct | 44.3% | [![W&B](https://img.shields.io/badge/W%26B-view-FFBE00?logo=wandb)](https://forge.coreweave.com/wandb/TMARS/rewardflow_neurips2026_main_logs_20261206/reports/Training-Logs-on-Search-%283B%29--VmlldzoxODQxNTA1OQ==?accessToken=w7sxxohtgfw4ccupiqmyfl5moibzk0gprif32577i6iacmpo32cdi1tebic42pca) |
| RewardFlow | Search (7 datasets) | Qwen2.5-7B-Instruct | 49.1% | [![W&B](https://img.shields.io/badge/W%26B-view-FFBE00?logo=wandb)](https://forge.coreweave.com/wandb/TMARS/rewardflow_neurips2026_main_logs_20261206/reports/Training-Logs-on-Search-%287B%29--VmlldzoxODQxNTA2MA==?accessToken=2sfq100d3l0pcxt9e21xia7n5d6vy4nkcqea3twwqnl5rzr836tiihochd76ds88) |

ALFWorld, WebShop and Sokoban report success rates. Search reports the
unweighted mean answer accuracy across seven QA datasets. The W&B links
provide training logs for the main experiments. Each ALFWorld, WebShop and
Sokoban report compares RewardFlow, GRPO, RLOO and GiGPO for one model size.
Search has separate 3B and 7B reports, each showing RewardFlow only.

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
Python-compatible environment selected for this recipe. Ensure that the
WebShop and training dependencies are compatible with that Python version.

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

local_dir="$HOME/data/searchR1"
python examples/search/searchr1_download.py --local_dir $local_dir
cat $local_dir/part_* > $local_dir/e5_Flat.index
gzip -d $local_dir/wiki-18.jsonl.gz
```

Set `save_path` in [retrieval_launch.sh](examples/search/retriever/retrieval_launch.sh)
to the directory containing the downloaded index and corpus before launching.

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

The ALFWorld entry point trains Qwen2.5-3B-Instruct. It prepares the
placeholder data files before starting training; ALFWorld supplies the actual tasks.

```bash
export CUDA_VISIBLE_DEVICES=0,1
bash examples/rewardflow_trainer/run_alfworld.sh
```

| Setting | Default value |
| --- | --- |
| Policy | Qwen2.5-3B-Instruct |
| Training seed | 0 |
| Training tasks per batch / trajectories per task | 16 / 8 |
| Maximum environment steps per trajectory | 50 |
| Optimizer updates | 150 |
| Discount / propagation | 0.9 / decay |
| Learning rate | 1e-6 |
| GPUs / tensor parallelism | 2 / 2 |

The [training launcher](examples/rewardflow_trainer/run_alfworld_rewardflow_3B.sh)
loads the [ALFWorld configuration](examples/rewardflow_trainer/config/alfworld_3b.yaml).
Pass Hydra overrides to customize settings,
for example to select an output path:

```bash
bash examples/rewardflow_trainer/run_alfworld.sh \
  trainer.default_local_dir=/path/to/checkpoints/rewardflow
```

Set `PYTHON=/path/to/environment/bin/python` to use a specific interpreter.

### Other environments

Training entry points for the other benchmarks:

```bash
bash examples/rewardflow_trainer/run_webshop.sh
bash examples/rewardflow_trainer/run_sokoban.sh
bash examples/rewardflow_trainer/run_search.sh
```

## Evaluate the trained model

```bash
export REWARDFLOW_EVAL_CHECKPOINT=/path/to/global_step_150
bash examples/rewardflow_trainer/eval_alfworld.sh
```

This evaluates inference seeds 0, 1 and 2 on `eval_in_distribution`, using 128
tasks, one sampled trajectory per task and temperature 0.4. It performs
validation only, without optimizer updates.

# Contributing

We welcome contributions to RewardFlow. Please open an [issue](https://github.com/tmlr-group/RewardFlow/issues) or submit a pull request.

# 🔗 Alpha Systems

RewardFlow connects trajectories at shared states to estimate rewards for individual actions. See how [AlphaHebe propagates rewards through the graph](https://github.com/tmlr-group/AlphaHebe/blob/main/alphahebe/optimization/methods/model/rewardflow/propagation.py) from successful states back to earlier actions.

| System | Role in the self-improvement loop |
| :---: | :--- |
| [<img src="https://raw.githubusercontent.com/AndrewZhou924/AndrewZhou924/35390eceba33069cba072776d42c10350629ca45/assets/alphaapollo-logo.svg" width="40" height="40" alt=""><br>**AlphaApollo**](https://github.com/tmlr-group/AlphaApollo) | **Reason**<br>Solve tasks with foundation models, tools, and skills. |
| [<img src="https://raw.githubusercontent.com/AndrewZhou924/AndrewZhou924/35390eceba33069cba072776d42c10350629ca45/assets/alphadiana-logo.svg" width="40" height="40" alt=""><br>**AlphaDiana**](https://github.com/tmlr-group/AlphaDiana) | **Measure**<br>Evaluate results, diagnose failures, and track costs. |
| [<img src="https://raw.githubusercontent.com/AndrewZhou924/AndrewZhou924/35390eceba33069cba072776d42c10350629ca45/assets/alphahebe-logo.svg" width="40" height="40" alt=""><br>**AlphaHebe**](https://github.com/tmlr-group/AlphaHebe) | **Improve**<br>Use feedback to refine the model or harness for the next run. |

# Acknowledgement

RewardFlow is built on [verl-agent](https://github.com/langfengQ/verl-agent).

# Citation

If you find RewardFlow useful, please cite our paper:

```bibtex
@inproceedings{feng2026rewardflow,
  title={RewardFlow: Can Action-Level Reward Be Estimated from State-Graph Topology in Agentic {RL}?},
  author={Xiao Feng and Bo Han and Zhanke Zhou and Jiaqi Fan and Jiangchao Yao and Ka Ho Li and Dahai Yu and Michael Ng},
  booktitle={The Fortieth Annual Conference on Neural Information Processing Systems},
  year={2026}
}
```
