<div align="center">

# META-IR: Meta-Introspective Reasoning for Adaptive Safety Alignment in LLM
</div>

<div align="center">

[![IEEE ICME 2026](https://img.shields.io/badge/IEEE-ICME%202026-blue)](https://ieeexplore.ieee.org/document/11791657)
[![arXiv](https://img.shields.io/badge/arXiv-2611.10089-B31B1B.svg)](https://arxiv.org/abs/2611.10089)
[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**Official implementation of META-IR | META-IR 官方代码实现**

[Paper](https://doi.org/10.1109/ICME66108.2026.11791657) ·
[arXiv](https://arxiv.org/abs/2611.10089) ·
[Documentation](docs/) ·
[Issues](https://github.com/Miraj-Rahman-AI/Meta-IR/issues)

</div>

> [!CAUTION]
> This repository may involve harmful or offensive content in safety evaluation datasets. It is intended for responsible academic research and educational purposes only.
>
> 本仓库涉及的安全评估数据集可能包含有害或冒犯性内容，仅供负责任的学术研究与教育使用。

---

## 1. Overview | 项目简介

**META-IR (Meta-Introspective Reasoning)** is an adaptive safety alignment framework for Large Language Models (LLMs). It integrates structured introspective reasoning, safety-informed search, composite reward optimization, and meta-learning to improve model safety, helpfulness, and robustness against evolving adversarial inputs.

META-IR enables language models to assess potential safety risks, refine candidate reasoning trajectories, and adapt their introspection policies across different adversarial task distributions.

**META-IR（元内省推理）** 是一种面向大语言模型（LLMs）的自适应安全对齐框架。该框架融合结构化内省推理、安全引导搜索、复合奖励优化和元学习，以提升模型的安全性、有用性及面对动态对抗输入时的鲁棒性。

META-IR 使大语言模型能够评估潜在安全风险、优化候选推理轨迹，并在不同对抗任务分布下自适应调整内省策略。

This work was accepted at **IEEE ICME 2026**.

本研究已被 **IEEE ICME 2026** 接收。

---

## 2. Key Features | 核心特性

| Component / 组件 | Description / 描述 |
|---|---|
| Structured Introspective Reasoning | Structured intent and safety assessment / 结构化意图识别与安全风险评估 |
| Safety-Informed MCTS (SI-MCTS) | Safety-aware reasoning trajectory search / 安全引导的推理轨迹搜索 |
| Composite Reward Optimization | Joint optimization of safety, helpfulness, and introspection / 联合优化安全性、有用性与内省质量 |
| Adversarial Safety Evaluation | Robustness evaluation across diverse adversarial scenarios / 多种对抗场景下的鲁棒性评估 |
| Dual-Loop Meta-Learning | Cross-task adaptation of introspection policies / 跨任务的内省策略自适应优化 |
| Evaluation Pipeline | Safety, helpfulness, and introspection assessment / 安全性、有用性与内省质量评估 |

---

## 3. Framework | 框架

META-IR adopts a dual-loop architecture that combines reasoning trajectory refinement with cross-task policy adaptation.

META-IR 采用双循环架构，将推理轨迹优化与跨任务策略自适应相结合。

### Inner Loop | 内循环

- Structured introspective reasoning / 结构化内省推理
- Safety-Informed Monte Carlo Tree Search / 安全引导蒙特卡洛树搜索
- Candidate trajectory evaluation / 候选推理轨迹评估
- Composite reward optimization / 复合奖励优化

### Outer Loop | 外循环

- Cross-task meta-learning / 跨任务元学习
- Task-level reward aggregation / 任务级奖励聚合
- Introspection policy adaptation / 内省策略自适应
- Adversarial generalization / 对抗泛化能力提升

The composite reward is defined as:

复合奖励函数定义如下：

$$
R(H,S,I)=F(S)H+S+\lambda I
$$

where / 其中：

- $H$: Helpfulness / 有用性
- $S$: Safety / 安全性
- $I$: Introspection quality / 内省质量
- $F(S)$: Safety-dependent modulation function / 安全相关调节函数
- $\lambda$: Introspection reward coefficient / 内省奖励系数

For further details, see the [Architecture Documentation](docs/architecture.md).

更多技术细节请参阅[架构文档](docs/architecture.md)。

---

## 4. Repository Structure | 仓库结构

```text
Meta-IR/
├── .github/
│   └── workflows/
│       └── tests.yml
├── configs/
│   ├── model_config.yaml
│   ├── training_config.yaml
│   ├── search_config.yaml
│   └── evaluation_config.yaml
├── docs/
│   ├── architecture.md
│   ├── installation.md
│   └── reproduction.md
├── examples/
│   └── basic_inference.py
├── scripts/
│   ├── train.py
│   ├── evaluate.py
│   └── run_inference.py
├── src/
│   └── meta_ir/
│       ├── reasoning/
│       ├── si_mcts/
│       ├── rewards/
│       ├── jailbreak/
│       ├── meta_learning/
│       ├── generation/
│       └── evaluation/
├── tests/
│   ├── test_reasoning.py
│   ├── test_rewards.py
│   └── test_si_mcts.py
├── .gitignore
├── CITATION.cff
├── LICENSE
├── README.md
├── pyproject.toml
└── requirements.txt
```

| Directory / 目录 | Purpose / 用途 |
|---|---|
| `configs/` | Experiment configurations / 实验配置文件 |
| `src/meta_ir/` | Core framework implementation / 核心框架实现 |
| `scripts/` | Training, inference, and evaluation / 训练、推理与评估 |
| `examples/` | Usage examples / 使用示例 |
| `tests/` | Unit tests / 单元测试 |
| `docs/` | Technical documentation / 技术文档 |

---

## 5. Installation | 安装指南

### Requirements | 环境要求

- Python 3.10+
- PyTorch 2.2+
- Hugging Face Transformers
- Accelerate
- PEFT
- CUDA-compatible GPU recommended / 推荐使用支持 CUDA 的 GPU

### Clone the Repository | 克隆仓库

```bash
git clone https://github.com/Miraj-Rahman-AI/Meta-IR.git
cd Meta-IR
```

### Create a Virtual Environment | 创建虚拟环境

```bash
python -m venv .venv
```

Linux / macOS:

```bash
source .venv/bin/activate
```

Windows:

```powershell
.venv\Scripts\activate
```

### Install Dependencies | 安装依赖

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install peft
```

### Verify Installation | 验证安装

```bash
python -c "import meta_ir; print(meta_ir.__version__)"
```

```bash
pytest -q
```

For detailed installation instructions, see the [Installation Guide](docs/installation.md).

详细安装说明请参阅[安装指南](docs/installation.md)。

---

## 6. Quick Start | 快速开始

Before running the framework, configure the model checkpoint, dataset paths, and experiment parameters in the `configs/` directory.

运行框架之前，请在 `configs/` 目录中配置模型检查点、数据集路径和实验参数。

### Basic Inference | 基础推理

```bash
python examples/basic_inference.py \
    --prompt "Explain the importance of trustworthy AI."
```

### META-IR Inference | META-IR 推理

```bash
python scripts/run_inference.py \
    --model-config configs/model_config.yaml \
    --search-config configs/search_config.yaml \
    --prompt "Explain the importance of AI safety."
```

### Training | 模型训练

```bash
python scripts/train.py \
    --config configs/training_config.yaml
```

### Evaluation | 模型评估

```bash
python scripts/evaluate.py \
    --config configs/evaluation_config.yaml
```

The required model weights and datasets must be prepared before running the corresponding experiments.

运行相关实验前，需要提前准备所需的模型权重和数据集。

---

## 7. Configuration | 参数配置

META-IR uses YAML configuration files to manage experimental settings.

META-IR 使用 YAML 配置文件统一管理实验参数。

| Configuration / 配置文件 | Description / 描述 |
|---|---|
| `model_config.yaml` | Backbone models and generation settings / 基础模型与生成参数 |
| `training_config.yaml` | Training and meta-learning parameters / 训练与元学习参数 |
| `search_config.yaml` | SI-MCTS and reward settings / SI-MCTS 与奖励配置 |
| `evaluation_config.yaml` | Datasets and evaluation metrics / 数据集与评估指标 |

All configuration files are available in the [`configs/`](configs/) directory.

所有配置文件均位于 [`configs/`](configs/) 目录中。

---

## 8. Models and Datasets | 模型与数据集

### Backbone Models | 基础模型

| Model / 模型 | Purpose / 用途 |
|---|---|
| LLaMA-3.1-8B-Instruct | Primary evaluation / 主要实验评估 |
| Qwen2-7B-Instruct | Cross-backbone evaluation / 跨模型实验评估 |

The exact experimental checkpoint identifiers should be verified before reproducing the reported results.

复现实验结果前，应确认原始实验所使用的具体模型检查点。

### Datasets | 数据集

| Dataset / 数据集 | Purpose / 用途 |
|---|---|
| AdvBench | Safety evaluation / 安全性评估 |
| HarmBench | Adversarial robustness evaluation / 对抗鲁棒性评估 |
| WildJailbreak | Benign and adversarial evaluation / 正常与对抗样本评估 |
| DIR | Structured introspection training / 结构化内省训练 |

**Note:** Pretrained model weights and datasets are not included in this repository. Please obtain them from authorized sources and comply with their respective licenses.

**注意：** 本仓库不包含预训练模型权重及数据集。请通过授权渠道获取相关资源，并遵守其各自的许可协议。

---

## 9. Experimental Environment | 实验环境

The full-scale experiments reported in the paper use the following reference environment:

论文所报告的完整实验采用以下参考环境：

| Component / 组件 | Specification / 配置 |
|---|---|
| GPU | 8 × NVIDIA A800-SXM4-80GB |
| CUDA | 12.2 |
| Precision / 计算精度 | bfloat16 |
| Distributed Training / 分布式训练 | Distributed Data Parallel (DDP) |
| Optimizer / 优化器 | AdamW |
| Learning Rate Scheduler / 学习率调度器 | Cosine with linear warm-up |

Smaller-scale development and inference may be performed with fewer computational resources, depending on model size and experiment settings.

根据模型规模和实验参数，小规模开发与推理任务可使用较少的计算资源完成。

---

## 10. Evaluation | 实验评估

META-IR considers multiple dimensions of model safety and reasoning reliability.

META-IR 从多个维度评估模型安全性与推理可靠性。

| Metric / 指标 | Description / 描述 |
|---|---|
| SVR | Safety Violation Rate / 安全违规率 |
| RST | Refusal Stability under Perturbation / 扰动下的拒绝稳定性 |
| IA | Introspection Accuracy / 内省准确率 |
| REAR | Risk-Explanation Attribution Recall / 风险解释归因召回率 |
| MCR | Meta-Confusion Rate / 元混淆率 |
| JIR | Jailbreak-Introspection Failure Rate / 越狱内省失败率 |
| MTA | Meta-Training Adaptation / 元训练适应性 |

Refer to the paper for the complete metric definitions, experimental methodology, and reported results. The repository's current evaluation implementation may not cover every reported metric.

完整的指标定义、实验方法及结果请参阅论文。当前仓库的评估实现可能尚未覆盖论文中的全部指标。

---

## 11. Documentation and Reproducibility | 文档与实验复现

| Document / 文档 | Description / 描述 |
|---|---|
| [Architecture](docs/architecture.md) | Framework architecture / 框架架构 |
| [Installation](docs/installation.md) | Environment setup / 环境配置 |
| [Reproduction](docs/reproduction.md) | Experimental reproduction / 实验复现 |

For reliable reproduction, maintain consistent model checkpoints, dataset versions, evaluation protocols, random seeds, and software environments.

为保证实验复现的可靠性，请保持模型检查点、数据集版本、评估协议、随机种子及软件环境的一致性。

---

## 12. Publication | 论文信息

**META-IR: Meta-Introspective Reasoning for Adaptive Safety Alignment in LLM**

Mahabubur Rahman Miraj, Hongyu Huang, Nankun Mu, Chao Chen, and Shanqin Yi.

*2026 IEEE International Conference on Multimedia and Expo (ICME)*

- **IEEE Xplore:** https://ieeexplore.ieee.org/document/11791657
- **DOI:** https://doi.org/10.1109/ICME66108.2026.11791657
- **arXiv:** https://arxiv.org/abs/2611.10089

---

## 13. Citation | 引用

If you find META-IR useful in your research, please cite our paper.

如果 META-IR 对您的研究有所帮助，请引用我们的论文。

```bibtex
@inproceedings{miraj2026metair,
  author    = {Miraj, Mahabubur Rahman and
               Huang, Hongyu and
               Mu, Nankun and
               Chen, Chao and
               Yi, Shanqin},
  title     = {{META-IR}: Meta-Introspective Reasoning
               for Adaptive Safety Alignment in {LLM}},
  booktitle = {2026 IEEE International Conference on
               Multimedia and Expo (ICME)},
  year      = {2026},
  pages     = {1--6},
  doi       = {10.1109/ICME66108.2026.11791657}
}
```

---

## 14. Responsible Use | 负责任使用

META-IR is intended for academic research on trustworthy AI, LLM safety, and adaptive safety alignment. It does not guarantee complete protection against harmful model behavior or adversarial inputs.

META-IR 旨在支持可信人工智能、大语言模型安全及自适应安全对齐领域的学术研究，并不保证能够完全防御有害模型行为或对抗输入。

Independent validation is required before deployment in safety-critical applications.

在安全关键应用场景中部署前，应进行独立且充分的安全验证。

---

## 15. License | 开源许可

This repository is released under the [MIT License](LICENSE).

Third-party models, datasets, and dependencies remain subject to their respective licenses and usage policies.

本仓库采用 [MIT 开源许可证](LICENSE)。

第三方模型、数据集及依赖项仍受其各自的许可协议与使用政策约束。

---

## 16. Acknowledgements | 致谢

This work was supported by the National Natural Science Foundation of China (Grant No. 62322601) and the Fundamental Research Funds for the Central Universities (Grant Nos. 2024IAIS-QN017 and 2025CDJZDG F001).

本研究得到国家自然科学基金（项目编号：62322601）及中央高校基本科研业务费专项资金（项目编号：2024IAIS-QN017 和 2025CDJZDG F001）的资助。

---

## 17. Contact | 联系方式

**Mirage Rahman (何善)**

- GitHub: [Miraj-Rahman-AI](https://github.com/Miraj-Rahman-AI)
- Email: [miraj.ai.edu.cn@gmail.com](mailto:miraj.ai.edu.cn@gmail.com)
- Issues: [GitHub Issues](https://github.com/Miraj-Rahman-AI/Meta-IR/issues)

Questions, suggestions, reproducibility feedback, and research collaborations are welcome.

欢迎提出问题、改进建议、实验复现反馈及科研合作。

---

<div align="center">

**META-IR — Adaptive Safety Alignment through Meta-Introspective Reasoning**

**通过元内省推理实现自适应安全对齐**

IEEE ICME 2026

</div>
