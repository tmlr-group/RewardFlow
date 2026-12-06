<p align="center">
    <img src="./docs/gigpo/logo-verl-agent.png" alt="verl-agent framework" width="55%">
</p>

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
  <a href="https://github.com/langfengQ/verl-agent"><img src="https://img.shields.io/badge/Built_on-verl--agent-blue?style=flat-square" alt="Built on verl-agent"></a>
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

This implementation builds on [verl-agent / GiGPO](https://github.com/langfengQ/verl-agent)
and [veRL](https://github.com/volcengine/verl). It retains verl-agent's step-independent
multi-turn rollouts, customizable history and memory, parallel environments,
and training examples.

# News



# Quick Feature Summary

| Feature Category | Supported Capabilities|
| - | - |
| **Interaction**          | ✅ Multi-turn Agent-Environment interaction<br>✅ Step-wise interaction<br>✅ Scalable for long-horizon tasks |
| **Memory**               | ✅ Fully customizable memory module<br>✅ Flexible history management|
| **Input Flexibility**    | ✅ Fully customizable per-step input structures |
| **Execution**            | ✅ Parallelized Gym environments<br>✅ Group environments support (for group-based RL)|
| **Model Support**        | ✅ Qwen3<br>✅ Qwen3-VL<br>✅ Qwen2.5<br>✅ Qwen2.5-VL<br>✅ LLaMA3.2<br>and more |
| **Modality**             | ✅ Text-only<br>✅ Text + Image (multi-modal) |
| **Lightweight Training** | ✅ Supports LoRA training |
| **Environments**         | ✅ ALFWorld<br>✅ WebShop<br> ✅ Search (Tool Calling)<br> ✅ Sokoban<br>✅ Gym Cards<br>✅ AppWorld |
| **RL Algorithms**        | ✅ RewardFlow<br>✅ GiGPO<br>✅ GRPO<br>✅ PPO<br>✅ DAPO<br>✅ GSPO<br>✅ RLOO<br>✅ REINFORCE++<br>✅ Dynamic sampling & clip-higher supported <br> and more |
| **Prompt-based Agent**   | ✅ GPT-4o prompt-based agent  |

# Framework Comparison

The comparison below describes the inherited verl-agent rollout framework.

<p align="center">
    <img src="./docs/gigpo/framework-comparison.png" alt="framework" width="100%">
</p>


# Table of Contents

- [RewardFlow Overview](#rewardflow-overview)
- [Key Features](#key-features)
- [Results](#results)
- [Installation](#installation)
  - [Install veRL](#install-verl)
  - [Install Supported Environments](#install-supported-environments)
    - [1. ALFWorld](#1-alfworld)
    - [2. WebShop](#2-webshop)
    - [3. Search](#3-search)
    - [4. Sokoban](#4-sokoban)
    - [5. Gym Cards](#5-gym-cards)
    - [6. AppWorld (Experimental)](#6-appworld-experimental)

- [Run Examples](#run-examples)
  - [RL Training](#rl-training)
    - [RewardFlow](#rewardflow)
    - [1. GiGPO](#1-gigpo)
    - [2. GRPO](#2-grpo)
    - [3. PPO](#3-ppo)
    - [4. RLOO](#4-rloo)
    - [5. DAPO](#5-dapo)
    - [6. GiGPO (dynamic)](#6-gigpo-dynamic)
  - [LoRA](#lora)
  - [Prompt-based Agent with GPT-4o](#prompt-based-agent-with-gpt-4o)

- [FAQ](#faq)
  - [1. Customize Memory Module](#1-customize-memory-module)
  - [2. Data Preparation](#2-data-preparation)
  - [3. Customize Your Own Prompts](#3-customize-your-own-prompts)
  - [4. Add New Environments](#4-add-new-environments)

- [Contributing](#contributing)
- [Acknowledgement](#acknowledgement)
- [Awesome Work Powered by verl-agent & GiGPO](#awesome-work-powered-by-verl-agent--gigpo)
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

# Key Features

The following capabilities are inherited from verl-agent. RewardFlow adds the
graph-based reward estimation and complementary advantages described above.

- **Multi-Turn Agent-Environment Interaction**

  `verl-agent` supports multi-step interactive loops between agents and environments. Agents perceive environmental feedback after each step, forming the basis for reinforcement learning.

- **Fully Customizable Memory Module & Per-Step Input Structure**

  `verl-agent` features a **customizable memory module** (see [here](./agent_system/memory)) that allows for flexibly choosing what history to include for each step. The input typically consists of the current observation along with a concise history summary at each step (see prompt [here](./agent_system/environments/prompts/webshop.py)). Developers can **freely define what to include, such as recent steps, key events, summaries, or external knowledge**. There's no requirement to concatenate the full history, and the input structure for each step is ***fully customizable***.

- **Scalable for Very Long-Horizon Optimization**

  Prior works like [RAGEN](https://github.com/RAGEN-AI/RAGEN) and [Search-R1](https://github.com/PeterGriffinJin/Search-R1) concatenate the entire history of states and responses. This causes the context length to grow rapidly with the number of turns, making them difficult to scale to long-horizon scenarios. In contrast, `verl-agent` constructs inputs step-by-step. Each input is concise and customizable. This design keeps the context length almost constant over time, making `verl-agent` highly scalable for long-horizon scenarios (e.g., 30–50 steps in ALFWorld) without running into token limits or inefficiency.

- **Parallelized Gym-Style Environments and Group Environments**

  `verl-agent` provides a gym-style interface with support for parallelized environments. This enables high-throughput rollouts, speeding up training. In addition, `verl-agent` introduces the concept of group environments. All environments within a group share identical initial states during `reset()`. This is especially useful for algorithms like GRPO and DAPO that require multiple rollouts on the same state. You can configure the number of rollouts per group using the `env.rollout.n` in [ppo_trainer.yaml](./verl/trainer/config/ppo_trainer.yaml) config file.

- **Support for Various Models**

  `verl-agent` supports a wide range of LLMs, including `Qwen3`, `Qwen3-VL`, `Qwen2.5`, `LLaMA3.2`, `Qwen2.5-VL`, and others, allowing flexibility for various deployment needs.

- **LoRA Fine-Tuning Support**

  `verl-agent` provides support for [LoRA](https://arxiv.org/abs/2106.09685) (Low-Rank Adaptation), significantly reducing computational cost. Now, `verl-agent` supports training 7B models using 2 H100 GPUs.

- **Vision-Language Agent Support**

  Beyond text-based agents, `verl-agent` also supports training vision-language agents. This enables multi-modal reasoning in environments where both visual perception and language understanding are required.

- **Rich Suite of Environments**

  `verl-agent` offers a diverse set of interactive environments including [Search-R1](https://github.com/PeterGriffinJin/Search-R1) experiment, embodied AI environments like [ALFWorld](https://github.com/alfworld/alfworld), visual games such as [Sokoban](https://github.com/mpSchrader/gym-sokoban) and [Gym Cards](https://github.com/RL4VLM/RL4VLM/blob/main/gym-cards/README.md), and digital interface control tasks like [WebShop](https://github.com/princeton-nlp/WebShop) and [AppWorld](https://github.com/stonybrooknlp/appworld/) (experimental).

- **Diverse RL Algorithms**

  `verl-agent` includes implementations of various RL algorithms, such as [GRPO](https://arxiv.org/abs/2402.03300), [PPO](https://arxiv.org/abs/1707.06347), [DAPO](https://arxiv.org/abs/2503.14476), [GSPO](https://arxiv.org/abs/2507.18071), [RLOO](https://arxiv.org/abs/2402.14740) and [GiGPO](https://arxiv.org/abs/2505.10978). It also supports several variants enhanced with dynamic sampling and clip-higher techniques.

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

## Install veRL

Use a CUDA-equipped Linux machine. From the root of this checkout:

```bash
conda create -n verl-agent python=3.12 -y
conda activate verl-agent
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
WebShop requires Python <=3.10, so begin by creating a new `verl-agent-webshop` environment
```bash
conda create -n verl-agent-webshop python==3.10 -y
conda activate verl-agent-webshop
```

Install WebShop
```bash
cd ./agent_system/environments/env_package/webshop/webshop
./setup.sh -d all
```

Note: If you encounter issues with gdown, you may need to visit `https://drive.google.com/`, get your Google Drive cookie, and paste it into `.cache/gdown/cookies.txt`.
Or you may need to manually download the files.

After WebShop is installed, return to the repository root and install the
training dependencies using the **Install veRL** instructions in the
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

### 5. Gym Cards

```bash
cd repo_root/
pip3 install -e ./agent_system/environments/env_package/gym_cards/gym-cards/
pip3 install gymnasium==0.29.1
pip3 install stable-baselines3==2.6.0
```
---

### 6. AppWorld (Experimental)
Install AppWorld package
```bash
cd repo_root/
pip install git+https://github.com/StonyBrookNLP/appworld.git
appworld install
pip install -e .
```
You can ignore the warning of incompatibility for appworld, because we don't run appworld in `verl-agent` environment.

Create a dedicated conda environment `appworld` for the AppWorld server:
```bash
conda create -n appworld python=3.12 -y
conda activate appworld
pip install git+https://github.com/StonyBrookNLP/appworld.git
appworld install
appworld download data
```


<!-- > ⚠️ **Important:**
To run an agent in any of these environments, you must first install and configure the corresponding environment. Please refer to the [Environment Setup Guide](agent_system/environments/README.md) for step-by-step installation instructions. -->

# Run Examples

## RL Training
We provide out-of-the-box scripts in the ["examples/"](./examples/) directory for training agents in different environments.

### RewardFlow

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

#### Evaluate the step-150 checkpoint

```bash
export REWARDFLOW_EVAL_CHECKPOINT=/path/to/global_step_150
bash examples/rewardflow_trainer/eval_alfworld.sh
```

This evaluates inference seeds 0, 1 and 2 on `eval_in_distribution`, using 128
tasks, one sampled trajectory per task and temperature 0.4. It performs
validation only and saves a separate console log for each seed.

The paper studies ALFWorld, WebShop, Sokoban and search tasks. Other historical
RewardFlow entry points are retained, but have not been newly performance-validated:

```bash
bash examples/rewardflow_trainer/run_webshop.sh
bash examples/rewardflow_trainer/run_sokoban.sh
bash examples/rewardflow_trainer/run_search.sh
```

The remaining examples below are inherited baseline recipes from verl-agent.

### 1. GiGPO
GiGPO is the upstream algorithm designed to support fine-grained credit assignment in long-horizon LLM agent training. It introduces a two-level grouping mechanism:

- Episode-level groups capture overall task success via total returns (like GRPO).
- Step-level groups gather repeated states across trajectories to compute relative advantages for individual actions.

GiGPO is fully critic-free, maintains the same GPU memory footprint and LLM rollout cost as GRPO, yet achieves significantly better training efficiency and performance.

```bash
bash examples/gigpo_trainer/run_alfworld.sh # ALFWorld
```
```bash
bash examples/gigpo_trainer/run_webshop.sh # WebShop
```
```bash
bash examples/gigpo_trainer/run_search.sh # Search
```
```bash
bash examples/gigpo_trainer/run_sokoban.sh # Sokoban
```

### 2. GRPO
GRPO is a critic-free algorithm that estimates relative advantages based on a group of full episode trajectories.
```bash
bash examples/grpo_trainer/run_alfworld.sh # ALFWorld
```
```bash
bash examples/grpo_trainer/run_webshop.sh # WebShop
```

### 3. PPO
PPO is a classic actor-critic algorithm that updates the policy using a clipped objective to ensure stable learning. It requires a separate value network (critic) to estimate state values.
```bash
bash examples/ppo_trainer/run_alfworld.sh # ALFWorld
```
```bash
bash examples/ppo_trainer/run_webshop.sh # WebShop
```

### 4. RLOO
For RLOO, we use a leave-one-out estimate and the PPO-clip update (instead of the REINFORCE update), making it closer to [LOOP](https://arxiv.org/abs/2502.01600).
```bash
bash examples/rloo_trainer/run_alfworld.sh # ALFWorld
```
```bash
bash examples/rloo_trainer/run_webshop.sh # WebShop
```

### 5. DAPO
DAPO enhances GRPO with techniques like dynamic sampling and clip-higher.
```bash
bash examples/dapo_trainer/run_alfworld.sh # ALFWorld
```
```bash
bash examples/dapo_trainer/run_webshop.sh # WebShop
```

### 6. GiGPO (dynamic)
GiGPO uses dynamic sampling and clip-higher from DAPO
```bash
bash examples/gigpo_dynamic_trainer/run_alfworld.sh # ALFWorld
```
```bash
bash examples/gigpo_dynamic_trainer/run_webshop.sh # WebShop
```

## LoRA
```bash
bash examples/gigpo_trainer/run_alfworld_lora.sh
```

## Prompt-based Agent with GPT-4o
We also provide a prompt-based GPT-4o agent.
```bash
bash examples/prompt_agent/run_gpt4o_agent.sh
```

# FAQ

## 1. Customize Memory Module
`verl-agent` supports a customizable and flexible memory system for managing and formatting interaction history between the agent and the environment. We provide a [SimpleMemory](./agent_system/memory/memory.py) implementation as a default starting point. This memory module is invoked within [env_manager.py](./agent_system/environments/env_manager.py) (i.e., `build_text_obs()`) to construct the observation at each step.

Developers are encouraged to extend this module with custom memory strategies, such as dynamic summarization, selective memory retention, or external knowledge integration, to improve the handling of long-horizon interaction histories.

## 2. Data Preparation
For most environments (e.g., ALFWorld, WebShop, Sokoban), we only use data preparation to indicate the modality, either "text" or "visual". For example, if the task is purely text-based, the data will just be an empty string "". If it involves visual input, it will be "\<image\>". As for agent input (including task instruction, observation and prompt), we follow the classical RL pipeline. That means the input of LLM agent comes from the environment's feedback through `env.step()`. In the case of search-r1 experiments where tasks are drawn from a dataset, we leverage the [env_kwargs](./examples/data_preprocess/preprocess_search_r1_dataset.py#L90) parameter to pass tasks into the environment, using: [envs.reset(kwargs=gen_batch.non_tensor_batch.pop('env_kwargs', None))](./agent_system/multi_turn_rollout/rollout_loop.py#L301).

## 3. Customize Your Own Prompts
We adopt a simple and minimal prompt format in our implementation. For example, in the WebShop environment:
```
You are an expert autonomous agent operating in the WebShop e‑commerce environment.
Your task is to: {task_description}. Prior to this step, you have already taken {step_count} step(s). Below are the most recent {history_length} observations and the corresponding actions you took: {action_history}. You are now at step {current_step} and your current observation is: {current_observation}. Your admissible actions of the current situation are: [{available_actions}].

Now it's your turn to take one action for the current step.
You should first reason step-by-step about the current situation, then think carefully which admissible action best advances the shopping goal. This reasoning process MUST be enclosed within <think> </think> tags. Once you've finished your reasoning, you should choose an admissible action for current step and present it within <action> </action> tags.
```
If you wish to further enhance or customize them, you can find and edit them in: [agent_system/environments/prompts](./agent_system/environments/prompts/).


## 4. Add New Environments
To add a new environment,

1. Create your environment package (gym-style interface and multi-process execution) in [agent_system/environments/env_package/](./agent_system/environments/env_package/)
2. Define the corresponding prompt files in [agent_system/environments/prompts](./agent_system/environments/prompts/).
3. Register your new environment in [env_manager.py](./agent_system/environments/env_manager.py), following the structure defined by [EnvironmentManagerBase](./agent_system/environments/base.py#L19).

For a reference implementation, see the webshop environment:

1. Environment package: [webshop package](./agent_system/environments/env_package/webshop)
2. Prompts: [webshop prompts](./agent_system/environments/prompts/webshop.py)
3. Environment Manager: [webshop env manager](./agent_system/environments/env_manager.py#L304)


# Contributing

We welcome contributions to RewardFlow. Please open an [issue](https://github.com/tmlr-group/RewardFlow/issues) or submit a pull request. For questions, contact [Xiao Feng](mailto:contributor-066@users.noreply.github.com).

Example contributions include:

- **AppWorld Bug Fixes**: Fixed compatibility issues and ensured stable integration with the experimental AppWorld environment.
- **Asynchronous Rollout**: Improved training efficiency and throughput by supporting asynchronous rollout pipelines.
- **Additional Environments**: Added support for additional interactive environments to expand the benchmark coverage and task diversity.

# Acknowledgement

RewardFlow builds on [verl-agent / GiGPO](https://github.com/langfengQ/verl-agent), whose codebase is built upon [veRL](https://github.com/volcengine/verl).
The supported environments are adapted from [ALFWorld](https://github.com/alfworld/alfworld), [Sokoban](https://github.com/mpSchrader/gym-sokoban), [SkyRL-Gym](https://github.com/NovaSky-AI/SkyRL/tree/main/skyrl-gym), [Search-R1](https://github.com/PeterGriffinJin/Search-R1), [Gym Cards](https://github.com/RL4VLM/RL4VLM/tree/main/gym-cards), [WebShop](https://github.com/princeton-nlp/WebShop), and [AppWorld](https://github.com/stonybrooknlp/appworld). We extend our gratitude to the authors and contributors of these projects for their valuable work.

The upstream verl-agent README credits the following contributors: WebShop bug fix ([@YSLIU627](https://github.com/YSLIU627)), GSPO support ([@MakeKJ](https://github.com/MakeKJ)), Qwen3-VL support ([@FabianSchuetze](https://github.com/FabianSchuetze)).

# Awesome Work Powered by verl-agent & GiGPO

The following list is retained from the upstream framework README.

- [HGPO](https://arxiv.org/pdf/2602.22817): **Hierarchy-of-Groups** Policy Optimization for Long-Horizon Agentic Tasks.
- [Dr. MAS](https://arxiv.org/abs/2602.08847): Stable **end-to-end RL** post-training for **multi-agent LLM systems**. [![[code]](https://img.shields.io/github/stars/langfengQ/DrMAS)](https://github.com/langfengQ/DrMAS)
- [AgentOCR](https://arxiv.org/abs/2601.04786): Efficient token compression by rendering multi-turn agent history into images and adopting agentic self-compression.
- [OpenManus-RL](https://github.com/OpenManus/OpenManus-RL): An open-source framework for live-stream reinforcement learning tuning of LLM agents. [![[code]](https://img.shields.io/github/stars/OpenManus/OpenManus-RL)](https://github.com/OpenManus/OpenManus-RL)
- [RLVMR](https://github.com/Tencent/DigitalHuman/tree/main/RLVMR): Providing agents with fine-grained meta-reasoning rewards in long-horizon tasks. [![[code]](https://img.shields.io/github/stars/Tencent/DigitalHuman)](https://github.com/Tencent/DigitalHuman/tree/main/RLVMR)
- [UI-S1](https://github.com/X-PLUG/MobileAgent/tree/main/UI-S1): A GUI automation model using semi-online reinforcement learning for stable long-horizon task execution. [![[code]](https://img.shields.io/github/stars/X-PLUG/MobileAgent)](https://github.com/X-PLUG/MobileAgent/tree/main/UI-S1)
- [Agent Learning via Early Experience](https://arxiv.org/pdf/2510.08558): A scalable, reward-free paradigm that bridges imitation learning and RL via implicit world modeling and self-reflection.
- [SPEAR](https://github.com/TencentYoutuResearch/SPEAR): **Self-imitation** with **Progressive Exploration** for Agentic Reinforcement Learning (ICLR 2026). [![[code]](https://img.shields.io/github/stars/TencentYoutuResearch/SPEAR)](https://github.com/TencentYoutuResearch/SPEAR/tree/main/)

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

The upstream framework citation is:

```bibtex
@article{feng2025group,
  title={Group-in-Group Policy Optimization for LLM Agent Training},
  author={Feng, Lang and Xue, Zhenghai and Liu, Tingcong and An, Bo},
  journal={arXiv preprint arXiv:2505.10978},
  year={2025}
}
```

# Star History

[![Star History Chart](https://api.star-history.com/svg?repos=tmlr-group/RewardFlow&type=Date)](https://www.star-history.com/#tmlr-group/RewardFlow&Date)
