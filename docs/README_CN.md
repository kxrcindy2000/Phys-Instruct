# 基于物理引导的少步扩散超快偏微分方程求解 (Phys-Instruct)
[![Blog](https://img.shields.io/badge/Blog-0366d6?logo=gitbook&logoColor=white)]()
[![Google Drive](https://img.shields.io/badge/GoogleDrive-34a853?logo=google-drive&logoColor=white)](https://drive.google.com/drive/folders/17wCFP9c0uybhqYIeDsA9bblaycSQ_Ro2?usp=drive_link)
[![arXiv](https://img.shields.io/badge/arXiv-2509.25035-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2602.03627)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg?logo=opensourcehardware&logoColor=white)](../LICENSE)
[![English](https://img.shields.io/badge/English-README-blue?logo=readme&logoColor=white)](../README.md)

作者：[Cindy Xiangrui Kong](https://scholar.google.com/citations?user=fZffN78AAAAJ&hl=en), [Yueqi Wang](https://scholar.google.com/citations?user=ovPOVR4AAAAJ&hl=en), [Haoyang Zheng](https://scholar.google.com/citations?hl=en&user=cq_f7MUAAAAJ&view_op=list_works&sortby=pubdate), [Weijian Luo](https://pkulwj1994.github.io/) 和 [Guang Lin](https://www.math.purdue.edu/~lin491/)


本仓库包含论文 **"Ultra Fast PDE Solving via Physics Guided Few-step Diffusion"** 的官方实现。

## 🔧 链接

- [核心特性](#core-features) - Phys-Instruct 的优势
- [仓库结构](#repository-structure) - 代码结构
- [支持的方法和PDEs](#supported-methods-and-pdes) - 完整的方法兼容性说明
- [安装](#installation) - 环境配置说明
- [使用与快速开始](#usage-and-quick-start) - 入门指南
- [参考文献与引用](#references-citation) - 参考文献

## 🔄 更新日志
* **2026-02-08**: 我们上传了数据生成、教师模型训练和评估的代码。
* **2026-02-03**: 我们将工作上传到了 [arXiv](https://arxiv.org/abs/2602.03627)。

## 🔄 To-Do-List
* 我们计划在论文被接收后发布 distillation 和 downstream tasks 的训练代码。

## 摘要

Diffusion-based models have demonstrated impressive accuracy and generalization in solving partial differential equations (PDEs). However, they still face significant limitations, such as high sampling costs and insufficient physical consistency, stemming from their many-step iterative sampling mechanism and lack of explicit physics constraints. To address these issues, we propose **Phys-Instruct**, a novel physics-guided distillation framework which not only (1) compresses a pre-trained diffusion PDE solver into a few-step generator via matching generator and prior diffusion distributions to enable rapid sampling, but also (2) enhances the physics consistency by explicitly injecting PDE knowledge through a PDE distillation guidance.

![Phys-Instruct 框架](physinstruct.png)

<a id="core-features"></a>
## 🎯 核心特性

Phys-Instruct 具有以下突出能力：

- **⚡ 超快PDE求解**：将200步扩散模型压缩为 **1-4步生成器**，同时保持高精度
  - 相比传统扩散采样实现 **50-200倍加速**
  - 近实时PDE解生成，适用于交互式应用

- **🔬 物理一致性解**：在蒸馏过程中显式强制执行PDE约束
  - 相比纯数据驱动方法显著提高物理一致性
  - 通过物理引导训练减少残差误差

- **🎓 蒸馏框架**：从强大的教师扩散模型迁移知识
  - 在大幅减少采样步骤的同时保持生成质量
  - 新颖的分布匹配 + PDE引导方法

- **🔧 全面的方法套件**：支持 **5种不同方法** 的统一框架
  - 标准扩散（EDM）、物理信息建模训练（PIDM）
  - 物理引导蒸馏（Phys-Instruct）
  - 推理时引导方法（DiffusionPDE、CoCoGen）

- **📐 多PDE支持**：在 **5种不同PDE类型** 上成功验证
  - Darcy流、Burgers方程、Navier-Stokes方程、Helmholtz方程、Poisson方程
  - 正问题和逆问题
  - 多样的空间尺度（32×32 到 128×128）

- **🚀 详细的代码说明和训练框架**：广泛文档的完整实现
  - 支持多GPU分布式训练
  - Google Drive提供预训练模型
  - 每种PDE类型的分步教程
  - 模块化设计便于后续应用和拓展

- **📊 强大的泛化能力**：在不同PDE参数下保持鲁棒性
  - 处理分布外场景
  - 灵活的条件机制

<a id="repository-structure"></a>
## 📁 仓库结构

```
phys-instruct/
├── configs/          
├── gen_data/         # PDE数据生成脚本（MATLAB/Python）
├── guidance/         # 物理引导模块
│   └── pde.py        
├── scripts/          # 启动实验的脚本
├── training/         # 核心训练逻辑和模型定义
│   ├── di_loss.py    
│   ├── networks.py   
│   └── ...
├── control_train.py  # 下游任务训练（正问题/逆问题）
├── edm_train.py      # 教师EDM模型训练入口
├── fix_t_train.py    # Phys-Instruct（蒸馏）训练入口
├── pidm_train.py     # PIDM基线训练入口
├── sample_eval.py    # 推理和评估脚本
├── environment.yml   
├── README.md         
└── LICENSE           
```


<a id="installation"></a>
## 安装

代码需要 Python 3.10 和 PyTorch。我们推荐使用 Anaconda 来管理环境。

```bash
conda env create -f environment.yml
conda activate diffPDE310
```


<a id="usage-and-quick-start"></a>
## 使用与快速开始

关于全面的训练和评估说明，请参考详细文档：

- **[📖 从这里开始](0_ReadMeFirst.md)** - 所有5种方法（EDM、PIDM、Phys-Instruct、DiffusionPDE、CoCoGen）的概述，包括统一的命令模板和参数说明
- **[Darcy Flow指南](1_Darcy_Flow_instruct.md)** - 从数据生成到评估的完整工作流程
- **[Poisson方程指南](2_Poisson_Equation_instruct.md)** - 基于MATLAB的数据生成和所有方法
- **[Navier-Stokes指南](3_Navier_Stokes_instruct.md)** - 伪谱求解器和所有方法
- **[Burgers方程指南](4_Burgers_Equation_instruct.md)** - 时空公式和所有方法
- **[Helmholtz方程指南](5_Inhomogeneous_Helmholtz_instruct.md)** - 振荡解和所有方法

### 快速开始：两个选项

#### 选项 1：使用预训练模型（推荐） ⭐

**步骤 1：下载预训练模型**

```bash
pip install gdown
mkdir -p ./path/to/your/logs/pretrained
cd ./path/to/your/logs/pretrained
gdown --folder https://drive.google.com/drive/folders/17wCFP9c0uybhqYIeDsA9bblaycSQ_Ro2
```

**步骤 2：立即运行评估**

```bash
# DiffusionPDE: 在预训练的EDM样本上的PDE引导
python sample_eval.py --pkl=./path/to/your/logs/pretrained/darcy_teacher.pkl --pde=darcy --num_steps=200 --zeta_pde=0.03 --pde_ratio=0.8

# Phys-Instruct: 超快4步推理
python sample_eval.py --pkl=./path/to/your/logs/pretrained/darcy_distilled_4step.pkl --pde=darcy --num_steps=4 --init_sigma=1.5 --sigma_min=0.02
```

#### 选项 2：训练你自己的模型

**生成数据：**
```bash
cd gen_data/static && python gen_darcy.py --out_dir ./path/to/your/data/ && cd ../../ && python merge_data.py
```

**训练 EDM 教师模型（标准扩散）：**
```bash
torchrun --standalone --nproc_per_node=2 edm_train.py --outdir=./path/to/your/logs/darcy_edm --data=./path/to/your/data/Darcy-merged/ --arch=ddpmpp --batch=64 --duration=200
```

**训练 PIDM（物理信息扩散）：**
```bash
torchrun --standalone --nproc_per_node=2 pidm_train.py --outdir=./path/to/your/logs/darcy_pidm --pde=darcy --pde-weight=1e-4 --duration=200
```

**训练 Phys-Instruct（蒸馏）**（论文接收后我们将发布代码）：
```bash
torchrun --standalone --nproc_per_node=2 fix_t_train.py --outdir=./path/to/your/logs/darcy_phys_instruct --pde=darcy --pde_loss_scaling=5e-3 --edm_model=darcy --duration=20
```

**评估（DiffusionPDE 或 CoCoGen）：**
```bash
# DiffusionPDE
python sample_eval.py --pkl=./path/to/your/logs/darcy_edm/network-snapshot.pkl --pde=darcy --num_steps=200 --zeta_pde=0.03 --pde_ratio=0.8

# CoCoGen（DiffusionPDE + 精炼步骤）
python sample_eval.py --pkl=./path/to/your/logs/darcy_edm/network-snapshot.pkl --pde=darcy --num_steps=200 --zeta_pde=0.03 --pde_ratio=0.8 --co_step=10
```

详细的参数说明请参见 [📖 从这里开始](0_ReadMeFirst.md)，完整工作流程请参见 [PDE特定指南](.)。

<a id="supported-methods-and-pdes"></a>
## 📊 支持的方法和PDEs

### 方法兼容性矩阵

<table>
<thead>
  <tr>
    <th rowspan="2">方法</th>
    <th rowspan="2">类型</th>
    <th colspan="5">支持的PDEs</th>
    <th rowspan="2">训练脚本</th>
    <th rowspan="2">状态</th>
  </tr>
  <tr>
    <th>Darcy</th>
    <th>Burgers</th>
    <th>Helmholtz</th>
    <th>Poisson</th>
    <th>Navier-Stokes</th>
  </tr>
</thead>
<tbody>
  <tr>
    <td><strong>EDM</strong></td>
    <td>教师模型（标准扩散）</td>
    <td>✅</td>
    <td>✅</td>
    <td>✅</td>
    <td>✅</td>
    <td>✅</td>
    <td><code>edm_train.py</code></td>
    <td>✅ <a href="https://drive.google.com/drive/folders/17wCFP9c0uybhqYIeDsA9bblaycSQ_Ro2?usp=drive_link">预训练模型</a></td>
  </tr>
  <tr>
    <td><strong>PIDM</strong></td>
    <td>物理信息训练</td>
    <td>✅</td>
    <td>✅</td>
    <td>✅</td>
    <td>✅</td>
    <td>✅</td>
    <td><code>pidm_train.py</code></td>
    <td>✅ <a href="https://drive.google.com/drive/folders/17wCFP9c0uybhqYIeDsA9bblaycSQ_Ro2?usp=drive_link">预训练模型</a></td>
  </tr>
  <tr>
    <td><strong>Phys-Instruct</strong></td>
    <td>物理引导蒸馏</td>
    <td>🔜*</td>
    <td>🔜*</td>
    <td>🔜*</td>
    <td>🔜*</td>
    <td>🔜*</td>
    <td><code>fix_t_train.py</code></td>
    <td>📝 论文接收后发布</td>
  </tr>
  <tr>
    <td><strong>DiffusionPDE</strong></td>
    <td>推理时引导</td>
    <td>✅</td>
    <td>✅</td>
    <td>✅</td>
    <td>✅</td>
    <td>✅</td>
    <td>使用EDM（<code>sample_eval.py</code>）</td>
    <td>✅ 无需训练</td>
  </tr>
  <tr>
    <td><strong>CoCoGen</strong></td>
    <td>增强的DiffusionPDE</td>
    <td>✅</td>
    <td>✅</td>
    <td>✅</td>
    <td>✅</td>
    <td>✅</td>
    <td>使用EDM（<code>sample_eval.py</code>）</td>
    <td>✅ 无需训练</td>
  </tr>
  <tr>
    <td><strong>ControlNet</strong></td>
    <td>1步Phys-Instruct变体</td>
    <td>✅</td>
    <td>🔜*</td>
    <td>🔜*</td>
    <td>🔜*</td>
    <td>🔜*</td>
    <td><code>control_train.py</code></td>
    <td>✅ 已提供</td>
  </tr>
</tbody>
</table>

> **注意：** 带有星号（*）标记的代码组件将在论文接收后发布。

### 关键实现细节

- **EDM训练**：完整的扩散模型训练，可选PDE损失加权（`--pde darcy --pde-weight 1e-4`）
- **PIDM**：训练期间带有显式PDE引导的EDM
- **Phys-Instruct (Fix-t)**：将EDM教师蒸馏为具有物理引导的少步（≤4步）生成器
- **DiffusionPDE和CoCoGen**：在采样期间应用于EDM的事后PDE引导方法（无需重新训练）
  - DiffusionPDE：200步EDM + PDE梯度引导
  - CoCoGen：DiffusionPDE结果 + 额外精炼步骤
- **数据生成**：Darcy、Burgers、NS的Python脚本；Helmholtz、Poisson的MATLAB脚本
- **数据规模**：
  - Darcy：32×32（具有2个通道：系数 `a` 和解 `u`）
  - Poisson：32×32
  - Navier-Stokes：64×64（速度场）
  - Burgers：128×128（1D时间PDE，时空样本）
  - Helmholtz：128×128

### 预训练模型可用性

模型可从 [Google Drive](https://drive.google.com/drive/folders/17wCFP9c0uybhqYIeDsA9bblaycSQ_Ro2?usp=drive_link) 下载：
- `darcy_edm.pkl` - Darcy流EDM教师模型
- `darcy_teacher.pkl` - 备用EDM教师检查点
- Google Drive上提供其他PDE预训练模型
- 还提供完整的训练数据（Darcy-merged/）

### 使用说明

1. **仅用于推理**：下载预训练的EDM模型，然后通过 `sample_eval.py` 使用您选择的PDE运行DiffusionPDE或CoCoGen
2. **用于蒸馏**：首先下载EDM教师模型，然后使用 `fix_t_train.py` 创建少步Phys-Instruct模型
3. **用于完整训练**：使用 `edm_train.py` 或 `pidm_train.py` 以及您准备的数据集
4. **数据格式**：Darcy使用HDF5（.h5）；查看 `gen_data/` 脚本以生成其他PDEs
5. **多GPU训练**：使用 `torchrun --nproc_per_node=N` 进行分布式训练（README中有示例）

## 📖 详细文档

关于每个PDE的完整工作流程，包括数据生成、训练和评估：

- **[📋 总体概览](0_ReadMeFirst_CN.md)** - 所有5种方法的统一命令模板和参数说明
- **[🌊 Darcy Flow](1_Darcy_Flow_instruct_CN.md)** - 椭圆型PDE与渗透率场的完整指南
- **[📐 Poisson方程](2_Poisson_Equation_instruct_CN.md)** - 基于MATLAB的数据生成和求解器工作流程
- **[💨 Navier-Stokes方程](3_Navier_Stokes_instruct_CN.md)** - 不可压缩流体动力学与伪谱方法
- **[🔄 Burgers方程](4_Burgers_Equation_instruct_CN.md)** - 1D非线性双曲PDE与时空公式
- **[📡 Helmholtz方程](5_Inhomogeneous_Helmholtz_instruct_CN.md)** - 具有振荡解的波动方程

<a id="references-citation"></a>
## 📚 参考文献与引用

本仓库基于 [**Diff-Instruct**](https://github.com/pkulwj1994/diff_instruct) 构建。我们也受到 [**EDM**](https://github.com/NVlabs/edm)、[**DiffusionPDE**](https://github.com/jhhuangchloe/DiffusionPDE) 和 [**PIRF**](https://github.com/mingze-yuan/PIRF) 的极大启发。

## 引用

如果您觉得此代码对您的研究有帮助，请引用我们的论文：

```bibtex
@article{kong2026ultra,
  title={Ultra Fast PDE Solving via Physics Guided Few-step Diffusion},
  author={Kong, Cindy Xiangrui and Wang, Yueqi and Zheng, Haoyang and Luo, Weijian and Lin, Guang},
  journal={arXiv preprint arXiv:2602.03627},
  year={2026}
}
```

### 理论基础

如果您对扩散蒸馏的理论背景感兴趣，我们建议您阅读这些相关工作：

**文本生成（DiDi-Instruct）：**
```bibtex
@article{zheng2025ultra,
  title={Ultra-fast language generation via discrete diffusion divergence instruct},
  author={Zheng, Haoyang and Liu, Xinyang and Kong, Cindy Xiangrui and Jiang, Nan and Hu, Zheyuan and Luo, Weijian and Deng, Wei and Lin, Guang},
  journal={arXiv preprint arXiv:2509.25035},
  year={2025}
}
```

**图像生成（Diff-Instruct和SIM）：**
```bibtex
@article{luo2023diff,
  title={Diff-instruct: A universal approach for transferring knowledge from pre-trained diffusion models},
  author={Luo, Weijian and Hu, Tianyang and Zhang, Shifeng and Sun, Jiacheng and Li, Zhenguo and Zhang, Zhihua},
  journal={Advances in Neural Information Processing Systems},
  volume={36},
  pages={76525--76546},
  year={2023}
}

@article{luo2024one,
  title={One-step diffusion distillation through score implicit matching},
  author={Luo, Weijian and Huang, Zemin and Geng, Zhengyang and Kolter, J Zico and Qi, Guo-jun},
  journal={Advances in Neural Information Processing Systems},
  volume={37},
  pages={115377--115408},
  year={2024}
}
```

### 相关工作与致谢

本工作基于多个基础项目和理论框架：

- **[Diff-Instruct](https://github.com/pkulwj1994/diff_instruct)** - 蒸馏框架的主要代码库基础
- **[EDM](https://github.com/NVlabs/edm)** - 阐明扩散模型的设计空间
- **[DiffusionPDE](https://github.com/jhhuangchloe/DiffusionPDE)** - 扩散模型的物理引导采样

## 许可证

本项目采用MIT许可证 - 详见 [LICENSE](../LICENSE) 。
