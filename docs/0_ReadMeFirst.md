[中文版本](0_ReadMeFirst_CN.md) | [English](0_ReadMeFirst.md)

# Quick Start Guide

This document provides complete training and inference instructions for all 5 methods (EDM, PIDM, DiffusionPDE, CoCoGen, Phys-Instruct).

## 1. Hardware Environment & Setup

### 1.1 Hardware Requirements
- **GPU**: NVIDIA H100, A100 (80GB) or V100 (32GB). Recommend 2~4 GPUs for multi-GPU training.
- **Memory Requirements**:
  - Darcy Flow (32×32): Single GPU with 16GB is sufficient
  - Navier-Stokes (64×64) & Burgers (128×128): Recommend 24GB+ or distributed multi-GPU training

### 1.2 Environment Setup
```bash
# Create environment
conda env create -f environment.yml

# Activate environment
conda activate diffPDE310
```

## 2. Quick Start: Download Pretrained Models

### 2.1 Available Pretrained Models

We provide pretrained models for quick evaluation on [Google Drive](https://drive.google.com/drive/folders/17wCFP9c0uybhqYIeDsA9bblaycSQ_Ro2?usp=drive_link):

### 2.2 Download Pretrained Models

#### Method 1: Using gdown (Recommended)

Install gdown if you haven't:
```bash
pip install gdown
```

Download to your logs directory:
```bash
mkdir -p ./path/to/your/logs/pretrained
cd ./path/to/your/logs/pretrained
gdown --folder https://drive.google.com/drive/folders/17wCFP9c0uybhqYIeDsA9bblaycSQ_Ro2
```

#### Method 2: Manual Download

1. Visit [Google Drive Folder](https://drive.google.com/drive/folders/17wCFP9c0uybhqYIeDsA9bblaycSQ_Ro2?usp=drive_link)
2. Download individual `.pkl` files
3. Place them in `./path/to/your/logs/pretrained/`

### 2.3 Verify Downloads

Check file sizes to ensure downloads are complete:
```bash
ls -lh ./path/to/your/logs/pretrained/
# You should see:
# darcy_teacher.pkl (213 MB)
# darcy_pidm.pkl (213 MB)
# darcy_distilled_4step.pkl (426 MB)
# etc.
```

---

## 3. Network Architecture Overview

We mainly consider **SongUNet** as the backbone network for diffusion models, adapted from the DDPM++ / NCSN++ design.

**Network Type**: U-Net-based diffusion model backbone

**Default Configuration** (DDPMPP preset):
- **Base Channels**: 128
- **Channel Multipliers**: [2, 2, 2] (3 resolution levels: 32 → 16 → 8 → 4)
- **Resolution Levels**: 4 stages (progressive downsampling from original resolution)
- **Residual Blocks per Level**: 4 UNetBlocks
- **Self-Attention**: Applied at 16×16 resolution
- **Input/Output Channels**: Depends on PDE type (scalar fields: 1, vector fields: 2 or more)
- **Time Embedding**: Positional Embedding
- **Dropout Rate**: 0.10
- **Total Parameters**: ~55.73 million (example: 32×32 resolution, single channel)

**Architectural Details**:
1. **Encoder**: Progressive downsampling to extract multi-scale features
2. **Decoder**: Progressive upsampling to recover resolution with skip connections
3. **Time Embedding**: Maps diffusion timestep $t$ to high-dimensional embedding
4. **Self-Attention Block**: Applied at bottleneck layer (lowest resolution) to capture global dependencies

---

## 4. Quick Workflow

This project supports 5 methods, listed in recommended order:

| Method | Type | Requires Training | Dependencies | Documentation Links |
|--------|------|------------------|--------------|---------------------|
| **EDM (Teacher)** | Standard Diffusion Model | ✓ Required | - | [Darcy](1_Darcy_Flow_instruct.md) etc. |
| **PIDM** | Physics-Informed EDM | ✓ Required | - | [Darcy](1_Darcy_Flow_instruct.md) etc. |
| **Phys-Instruct** | Physics-Guided Distillation | ✓ Required | EDM Teacher | [Darcy](1_Darcy_Flow_instruct.md) etc. |
| **DiffusionPDE** | Inference-time Physics Guidance | ✗ Inference Only | EDM Teacher | [Darcy](1_Darcy_Flow_instruct.md) etc. |
| **CoCoGen** | DiffusionPDE Enhanced | ✗ Inference Only | EDM Teacher | [Darcy](1_Darcy_Flow_instruct.md) etc. |

---

## 5. Core Method Descriptions

### 5.1 EDM (Elucidating the Design Space)

**Purpose**: Train a standard unconditional diffusion model as Teacher.

**Script**: `edm_train.py`

**Basic Command** (Darcy example):
```bash
torchrun --standalone --nproc_per_node=2 edm_train.py \
    --outdir=./path/to/your/logs/darcy_edm_teacher \
    --data=./path/to/your/data/Darcy-merged/ \
    --arch=ddpmpp \
    --batch=64 \
    --duration=200 \
    --ema=0.05
```

**Key Parameters**:
- `--data`: Data path (preprocessed to .npy or .zip format)
- `--batch`: Total batch size
- `--duration`: Training duration (unit: million images). `200` means ~200M samples
- `--ema`: EMA decay coefficient, typically 0.05

**Output**: `./path/to/your/logs/darcy_edm_teacher/network-snapshot.pkl` (final model)

**Pretrained Models**: [Google Drive](https://drive.google.com/drive/folders/17wCFP9c0uybhqYIeDsA9bblaycSQ_Ro2?usp=drive_link) download `darcy_edm.pkl` or `darcy_teacher.pkl`

---

### 5.2 PIDM (Physics-Informed Diffusion Model)

**Purpose**: EDM with PDE constraints added during training.

**Script**: `pidm_train.py`

**Basic Command** (Darcy example):
```bash
torchrun --standalone --nproc_per_node=2 pidm_train.py \
    --outdir=./path/to/your/logs/darcy_pidm \
    --data=./path/to/your/data/Darcy-merged/ \
    --pde=darcy \
    --pde-weight=1e-4 \
    --arch=ddpmpp \
    --batch=64 \
    --duration=200
```

**Key Parameters**:
- `--pde`: PDE type (`darcy`, `burgers`, `ns`, `poisson`, `helmholtz`)
- `--pde-weight`: PDE Loss weight. Recommend `1e-4` (too large causes training instability)

**Output**: `./path/to/your/logs/darcy_pidm/network-snapshot.pkl`

---

### 5.3 Phys-Instruct (Physics-Guided Distillation) ⭐ Recommended

**Purpose**: Distill EDM Teacher into Few-step Generator (1~4 steps) while maintaining physical accuracy.

**Script**: `fix_t_train.py`

**Prerequisites**: Complete 3.1 EDM Teacher training, or download pretrained model from Google Drive.

**Basic Command** (Darcy example):
```bash
torchrun --standalone --nproc_per_node=2 fix_t_train.py \
    --outdir=./path/to/your/logs/darcy_phys_instruct \
    --data=./path/to/your/data/Darcy-merged/ \
    --pde=darcy \
    --init_sigma=1.5 \
    --edm_sigma_min=0.02 \ 
    --pde_loss_scaling=5e-3 \
    --edm_model=darcy \
    --arch=ddpmpp \
    --batch=32 \
    --duration=20 \
    --num_step=4
```

**Key Parameters**:
- `--pde`: PDE type
- `--pde_loss_scaling`: PDE Loss weight (see PDE-specific documentation for recommended values)
- `--edm_model`: Key to teacher model path (`.pkl` file)
- `--duration`: Distillation typically requires only 10~20M images
- `--num_step`: Target sampling steps (1~4)

**Output**: `./path/to/your/logs/darcy_phys_instruct/network-snapshot.pkl` (Few-step Generator)

**Performance**: Compared to EDM 200-step sampling, **50~200× speedup** with no accuracy loss.

---

### 5.4 DiffusionPDE (Inference-time Physics Guidance)

**Purpose**: Add PDE gradient guidance at each step during EDM Teacher sampling. No additional training required.

**Script**: `sample_eval.py`

**Basic Command** (Darcy example):
```bash
python sample_eval.py \
    --pkl=./path/to/your/logs/darcy_edm_teacher/network-snapshot.pkl \
    --pde=darcy \
    --num_steps=200 \
    --init_sigma=80 \
    --zeta_pde=0.03 \
    --pde_ratio=0.8 \
    --samples=1280 \
    --save_mat=./path/to/your/res/darcy_diffusionpde.mat
```

**Key Parameters**:
- `--pkl`: Teacher model path
- `--pde`: PDE type
- `--num_steps`: Sampling steps (200 recommended for DiffusionPDE)
- `--zeta_pde`: PDE gradient guidance weight (typically 0.01~0.1)
- `--pde_ratio`: When to start guidance (0.8 means last 20% of steps)
- `--samples`: Number of samples to generate

**Output**: `.mat` file containing generated samples

**Config File**: Can also use `./path/to/your/configs/sample_eval_diffusionpde.yaml`

---

### 5.5 CoCoGen (DiffusionPDE Enhanced)

**Purpose**: Based on DiffusionPDE results, add several pure PDE optimization steps.

**Script**: `sample_eval.py`

**Basic Command** (Darcy example):
```bash
python sample_eval.py \
    --pkl=./path/to/your/logs/darcy_edm_teacher/network-snapshot.pkl \
    --pde=darcy \
    --num_steps=200 \
    --init_sigma=80 \
    --zeta_pde=0.03 \
    --pde_ratio=0.8 \
    --co_step=10 \
    --samples=1280 \
    --save_mat=./res/darcy_cocogen.mat
```

**Key Parameters**:
- Basic parameters same as DiffusionPDE
- `--co_step`: Additional refinement steps (typically 5~20)

**Performance Improvement**: CoCoGen typically reduces PDE residual by 10~20% compared to DiffusionPDE.

**Config File**: `configs/sample_eval_cocogen.yaml`

---

## 5. Unified Parameter Description

| Parameter | Description | Recommended Value |
|-----------|-------------|-------------------|
| `--outdir` | Training output directory | `./logs/...` |
| `--data` | Dataset path | `./data/PDE-merged/` |
| `--arch` | Network architecture | `ddpmpp` (recommended) |
| `--batch` | Total Batch Size | 64 or 128 |
| `--batch-gpu` | Per-GPU Batch Size limit | 32 or 64 |
| `--lr` | Learning rate | 1e-4 or auto-adjust |
| `--duration` | Training duration (unit: Mimg) | 200 (EDM/PIDM), 10~20 (Phys-Instruct) |
| `--tick` | Print progress every N Kimg | 50 |
| `--snap` | Save checkpoint every N ticks | 50 |

---

## 6. Evaluation Metrics

Generated samples are evaluated through PDE residual error.

$$\text{RMSE} = \sqrt{\frac{1}{N} \sum_{i=1}^N \| \mathcal{F}(u_i) \|^2}$$

Where $\mathcal{F}$ is the PDE operator, $u_i$ is the generated sample. Specific implementation in `guidance/pde.py`.

---

## 7. Detailed PDE Guides

For each PDE's data generation, hyperparameter tuning, and result interpretation, see corresponding documentation:

- [**Darcy Flow**](1_Darcy_Flow_instruct.md)
- [**Poisson Equation**](2_Poisson_Equation_instruct.md)
- [**Navier-Stokes**](3_Navier_Stokes_instruct.md)
- [**Burgers Equation**](4_Burgers_Equation_instruct.md)
- [**Inhomogeneous Helmholtz**](5_Inhomogeneous_Helmholtz_instruct.md)
