# Ultra Fast PDE Solving via Physics Guided Few-step Diffusion (Phys-Instruct)
[![Blog](https://img.shields.io/badge/Blog-0366d6?logo=gitbook&logoColor=white)]()
[![Google Drive](https://img.shields.io/badge/GoogleDrive-34a853?logo=google-drive&logoColor=white)](https://drive.google.com/drive/folders/17wCFP9c0uybhqYIeDsA9bblaycSQ_Ro2?usp=drive_link)
[![arXiv](https://img.shields.io/badge/arXiv-2509.25035-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2602.03627)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg?logo=opensourcehardware&logoColor=white)](./LICENSE)
[![中文](https://img.shields.io/badge/中文-README-red?logo=readme&logoColor=white)](./docs/README_CN.md)

By [Cindy Xiangrui Kong](https://scholar.google.com/citations?user=fZffN78AAAAJ&hl=en), [Yueqi Wang](https://scholar.google.com/citations?user=ovPOVR4AAAAJ&hl=en), [Haoyang Zheng](https://scholar.google.com/citations?hl=en&user=cq_f7MUAAAAJ&view_op=list_works&sortby=pubdate), [Weijian Luo](https://pkulwj1994.github.io/) and [Guang Lin](https://www.math.purdue.edu/~lin491/)


This repository contains the official implementation of the paper **"Ultra Fast PDE Solving via Physics Guided Few-step Diffusion"**.

## 🔄 Updates
* **2026-02-08**: We uploaded the code for data generation, teacher model training and evaluation.
* **2026-02-03**: We uploaded our work to [arXiv](https://arxiv.org/abs/2602.03627).

## 🔄 Todo
* We plan to release the code for distillation and downstream task training after paper acceptance.

## 🔧 Quick Links
- [Key Features](#key-features) - What makes Phys-Instruct unique
- [Repository Structure](#repository-structure) - Code organization
- [Supported Methods & PDEs](#supported-methods-pdes) - Compatibility matrix
- [Environment Installation](#environment-installation) - Environment setup instructions
- [Usage & Quick Start](#usage-quick-start) - Getting started guide
- [References & Citation](#references-citation) - Cite this work if you find this repo is useful
  
## Abstract

Diffusion-based models have demonstrated impressive accuracy and generalization in solving partial differential equations (PDEs). However, they still face significant limitations, such as high sampling costs and insufficient physical consistency, stemming from their many-step iterative sampling mechanism and lack of explicit physics constraints. To address these issues, we propose **Phys-Instruct**, a novel physics-guided distillation framework which not only (1) compresses a pre-trained diffusion PDE solver into a few-step generator via matching generator and prior diffusion distributions to enable rapid sampling, but also (2) enhances the physics consistency by explicitly injecting PDE knowledge through a PDE distillation guidance.

![Phys-Instruct Framework](docs/physinstruct.png)

<a id="key-features"></a>
## 🎯 Key Features

Phys-Instruct stands out with the following capabilities:

- **Comprehensive Method Suite**: Unified framework supporting **5 different baselines/approaches**
  - Standard diffusion (EDM), physics-informed training (PIDM)
  - Inference-time guidance methods (DiffusionPDE, CoCoGen)
  - Physics-guided distillation (Phys-Instruct)

- **Multi-PDE Support**: Successfully validated on **5 different PDE types**
  - Darcy Flow, Burgers Equation, Navier-Stokes, Helmholtz, Poisson
  - Support downstream forward and inverse problems
  - Diverse spatial scales (from 32×32 to 128×128)

- **Production-Ready Code**: Complete implementation with extensive documentation
  - Single/Multi-GPU distributed training support
  - Pretrained models available
  - Step-by-step instructions for each PDE type

- **Strong Generalization**: Maintains robustness across different PDE parameters
  - Flexible conditioning mechanisms

<a id="repository-structure"></a>
## 📁 Repository Structure

```
phys-instruct/
├── configs/          
├── gen_data/         # Scripts for PDE data generation (MATLAB/Python)
├── guidance/         # Physics guidance modules 
│   └── pde.py        
├── scripts/          # Shell scripts for launching experiments
├── training/         # Core training logic and model definitions
│   ├── di_loss.py    
│   ├── networks.py   
│   └── ...
├── control_train.py  # Downstream task training (forward/inverse)
├── edm_train.py      # Teacher EDM model training entry point
├── fix_t_train.py  # Phys-Instruct (distillation) training entry point
├── pidm_train.py     # PIDM baseline training entry point
├── sample_eval.py    # Inference and evaluation script
├── environment.yml   
├── README.md         
└── LICENSE           
```


<a id="supported-methods-pdes"></a>
## 📊 Supported Methods & PDEs

### Method Compatibility Matrix

<table>
<thead>
  <tr>
    <th rowspan="2">Method</th>
    <th rowspan="2">Type</th>
    <th colspan="5">Supported PDEs</th>
    <th rowspan="2">Training Script</th>
    <th rowspan="2">Status</th>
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
    <td>Teacher (Standard Diffusion)</td>
    <td>✅</td>
    <td>✅</td>
    <td>✅</td>
    <td>✅</td>
    <td>✅</td>
    <td><code>edm_train.py</code></td>
    <td>✅ <a href="https://drive.google.com/drive/folders/17wCFP9c0uybhqYIeDsA9bblaycSQ_Ro2?usp=drive_link">Pretrained</a></td>
  </tr>
  <tr>
    <td><strong>PIDM</strong></td>
    <td>Physics-Informed Training</td>
    <td>✅</td>
    <td>✅</td>
    <td>✅</td>
    <td>✅</td>
    <td>✅</td>
    <td><code>pidm_train.py</code></td>
    <td>✅ <a href="https://drive.google.com/drive/folders/17wCFP9c0uybhqYIeDsA9bblaycSQ_Ro2?usp=drive_link">Pretrained</a></td>
  </tr>
  <tr>
    <td><strong>Phys-Instruct</strong></td>
    <td>Physics-Guided Distillation</td>
    <td>🔜*</td>
    <td>🔜*</td>
    <td>🔜*</td>
    <td>🔜*</td>
    <td>🔜*</td>
    <td><code>fix_t_train.py</code></td>
    <td>📝 Upon Acceptance</td>
  </tr>
  <tr>
    <td><strong>DiffusionPDE</strong></td>
    <td>Inference-Time Guidance</td>
    <td>✅</td>
    <td>✅</td>
    <td>✅</td>
    <td>✅</td>
    <td>✅</td>
    <td>Uses EDM (<code>sample_eval.py</code>)</td>
    <td>✅ No Training Needed</td>
  </tr>
  <tr>
    <td><strong>CoCoGen</strong></td>
    <td>Enhanced DiffusionPDE</td>
    <td>✅</td>
    <td>✅</td>
    <td>✅</td>
    <td>✅</td>
    <td>✅</td>
    <td>Uses EDM (<code>sample_eval.py</code>)</td>
    <td>✅ No Training Needed</td>
  </tr>
  <tr>
    <td><strong>ControlNet</strong></td>
    <td>1-Step Phys-Instruct Variant</td>
    <td>✅</td>
    <td>🔜*</td>
    <td>🔜*</td>
    <td>🔜*</td>
    <td>🔜*</td>
    <td><code>control_train.py</code></td>
    <td>✅ Available</td>
  </tr>
</tbody>
</table>

> **Note:** Code components marked with an asterisk (*) will be released upon paper acceptance.

### Key Implementation Details

- **EDM Training**: Full diffusion model training with PDE data 
- **PIDM**: EDM with explicit PDE guidance during training (`--pde darcy --pde_weight 1e-4`)
- **Phys-Instruct (Fix-t)**: Distills EDM teacher into few-step (≤4 steps) generator with physics guidance
- **DiffusionPDE & CoCoGen**: Post-hoc PDE guidance methods applied to EDM during sampling (no retraining needed)
  - DiffusionPDE: 200-step EDM + PDE gradient guidance
  - CoCoGen: DiffusionPDE result + additional refinement steps
- **Data Generation**: Python scripts for Darcy, Burgers, NS; MATLAB scripts for Helmholtz, Poisson
- **Data Scales**: 
  - Darcy: 32×32×2 (with 2 channels: coefficient `a` and solution `u`)
  - Poisson: 32×32×2
  - Navier-Stokes: 64×64×2 (velocity field)
  - Burgers: 128×128×1 (1D temporal PDE, spatio-temporal samples)
  - Helmholtz: 128×128×2

### Pretrained Models Availability

Models can be downloaded from [Google Drive](https://drive.google.com/drive/folders/17wCFP9c0uybhqYIeDsA9bblaycSQ_Ro2?usp=drive_link):
- `darcy_edm.pkl` - Darcy Flow EDM teacher model
- `darcy_pidm.pkl` - Darcy Flow PIDM model
- `darcy_distilled_4step.pkl` - 4 step Darcy Flow Phys-Instruct model
- `darcy_forward.pkl` - Darcy Flow forward problem model
- Full training data (Darcy-merged/) also provided

### Usage Notes

1. **For Inference Only**: Download pretrained EDM model, then run DiffusionPDE or CoCoGen with your chosen PDE via `sample_eval.py`
2. **For Distillation**: Download EDM teacher model first, then use `fix_t_train.py` to create few-step Phys-Instruct model
3. **For Full Training**: Use `edm_train.py` or `pidm_train.py` with your prepared dataset
4. **Data Format**: HDF5 (.h5) for Darcy; check `gen_data/` scripts for generating other PDEs
5. **Multi-GPU Training**: Use `torchrun --nproc_per_node=N` for distributed training (examples in README)

<a id="environment-installation"></a>
## ⚙️ Environment Installation

The code requires Python 3.10 and PyTorch. We recommend using Anaconda to manage the environment.

```bash
conda env create -f environment.yml
conda activate diffPDE310
```

<a id="usage-quick-start"></a>
## 🚀 Usage & Quick Start

For comprehensive training and evaluation instructions, please refer to the detailed documentation:

- **[Start Here](docs/0_ReadMeFirst.md)** - Overview of all 5 methods (EDM, PIDM, Phys-Instruct, DiffusionPDE, CoCoGen) with unified command templates and parameter explanations
- **[Darcy Flow Guide](docs/1_Darcy_Flow_instruct.md)** - Complete workflow from data generation to evaluation
- **[Poisson Equation Guide](docs/2_Poisson_Equation_instruct.md)** - MATLAB-based data generation and all methods
- **[Navier-Stokes Guide](docs/3_Navier_Stokes_instruct.md)** - Pseudo-spectral solver and all methods
- **[Burgers Equation Guide](docs/4_Burgers_Equation_instruct.md)** - Space-time formulation and all methods
- **[Helmholtz Equation Guide](docs/5_Inhomogeneous_Helmholtz_instruct.md)** - Oscillatory solutions and all methods

### Quick Start: Two Options

#### Option 1: Use Pretrained Models (Recommended) ⭐

**Step 1: Download pretrained models**

```bash
pip install gdown
mkdir -p ./path/to/your/logs/pretrained
cd ./path/to/your/logs/pretrained
gdown --folder https://drive.google.com/drive/folders/17wCFP9c0uybhqYIeDsA9bblaycSQ_Ro2
```

**Step 2: Run evaluation immediately**

```bash
# Phys-Instruct: Ultra-fast 4-step inference
python sample_eval.py --pkl=./path/to/your/logs/pretrained/darcy_distilled_4step.pkl --pde=darcy --num_steps=4 --init_sigma=1.5 --sigma_min=0.02
```

#### Option 2: Train Your Own Models

**Generate data:**
```bash
cd gen_data/static && python gen_darcy.py --out_dir ./path/to/your/data/ && cd ../../ && python merge_data.py
```

**Train EDM Teacher (Standard Diffusion):**
```bash
torchrun --standalone --nproc_per_node=2 edm_train.py --outdir=./path/to/your/logs/darcy_edm --data=./path/to/your/data/Darcy-merged/ --arch=ddpmpp --batch=64 --duration=200
```

**Train PIDM (Physics-Informed Diffusion):**
```bash
torchrun --standalone --nproc_per_node=2 pidm_train.py --outdir=./path/to/your/logs/darcy_pidm --pde=darcy --pde-weight=1e-4 --duration=200
```

**Train Phys-Instruct (Distillation)** (we will release the code once the paper is accepted):
```bash
torchrun --standalone --nproc_per_node=2 fix_t_train.py --outdir=./path/to/your/logs/darcy_phys_instruct --pde=darcy --num_step=4 --pde_loss_scaling=5e-3 --edm_model=darcy --duration=20
```

**Evaluate (EDM, PIDM, DiffusionPDE or CoCoGen):**
```bash
# EDM
python sample_eval.py --pkl=./path/to/your/logs/darcy_edm/network-snapshot.pkl --pde=darcy --num_steps=200 --zeta_pde=0 

# PIDM
python sample_eval.py --pkl=./path/to/your/logs/darcy_pidm/network-snapshot.pkl --pde=darcy --num_steps=200 --zeta_pde=0 

# DiffusionPDE
python sample_eval.py --pkl=./path/to/your/logs/darcy_edm/network-snapshot.pkl --pde=darcy --num_steps=200 --zeta_pde=0.03 --pde_ratio=0.8

# CoCoGen (DiffusionPDE + refinement)
python sample_eval.py --pkl=./path/to/your/logs/darcy_edm/network-snapshot.pkl --pde=darcy --num_steps=200 --zeta_pde=0.03 --pde_ratio=0.8 --co_step=10
```

See [📖 ReadMeFirst](docs/0_ReadMeFirst.md) for detailed parameter explanations.

<a id="references-citation"></a>
## 📚 References & Citation

This repository is built upon [**Diff-Instruct**](https://github.com/pkulwj1994/diff_instruct). we are also greatly inspired by [**EDM**](https://github.com/NVlabs/edm), [**DiffusionPDE**](https://github.com/jhhuangchloe/DiffusionPDE) and [**PIRF**](https://github.com/mingze-yuan/PIRF).

## Citation

If you find this code useful for your research, please cite our paper:

```bibtex
@article{kong2026ultra,
  title={Ultra Fast PDE Solving via Physics Guided Few-step Diffusion},
  author={Kong, Cindy Xiangrui and Wang, Yueqi and Zheng, Haoyang and Luo, Weijian and Lin, Guang},
  journal={arXiv preprint arXiv:2602.03627},
  year={2026}
}
```

### Theoretical Foundations

If you're interested in the theoretical background of diffusion distillation, we recommend citing these related works:

**Text Generation (DiDi-Instruct):**
```bibtex
@article{zheng2025ultra,
  title={Ultra-fast language generation via discrete diffusion divergence instruct},
  author={Zheng, Haoyang and Liu, Xinyang and Kong, Cindy Xiangrui and Jiang, Nan and Hu, Zheyuan and Luo, Weijian and Deng, Wei and Lin, Guang},
  journal={arXiv preprint arXiv:2509.25035},
  year={2025}
}
```

**Image Generation (Diff-Instruct & SIM):**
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

### Related Works & Acknowledgments

This work builds upon several foundational projects and theoretical frameworks:

- **[Diff-Instruct](https://github.com/pkulwj1994/diff_instruct)** - Primary codebase foundation for distillation framework
- **[EDM](https://github.com/NVlabs/edm)** - Elucidating the Design Space of Diffusion Models
- **[DiffusionPDE](https://github.com/jhhuangchloe/DiffusionPDE)** - Physics-guided sampling for diffusion models

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
