[English Version](0_ReadMeFirst.md) | [中文版本](0_ReadMeFirst_CN.md)

# 快速开始指南 (Quick Start)

本文档提供所有方法（EDM, PIDM, DiffusionPDE, CoCoGen, Phys-Instruct）的完整训练与推理说明。

## 1. 硬件环境 & 环境搭建

### 1.1 硬件要求
- **GPU**: NVIDIA H100, A100 (80GB), 或 V100 (32GB)。建议使用 2~4 张卡进行多卡训练。
- **显存要求**：
  - Darcy Flow (32x32): 单卡 16GB 即可
  - Navier-Stokes (64x64) & Burgers (128x128): 建议 24GB+ 或多卡分布式训练

### 1.2 环境搭建
```bash
# 创建环境
conda env create -f environment.yml

# 激活环境
conda activate diffPDE310
```

## 2. 快速开始：下载预训练模型

### 2.1 可用预训练模型

我们在 [Google Drive](https://drive.google.com/drive/folders/17wCFP9c0uybhqYIeDsA9bblaycSQ_Ro2?usp=drive_link) 上提供了用于参考的预训练模型。

### 2.2 下载预训练模型

#### 方法 1：使用 gdown（推荐）

如果还没安装 gdown：
```bash
pip install gdown
```

下载到本地日志目录：
```bash
mkdir -p ./path/to/your/logs/pretrained
cd ./path/to/your/logs/pretrained
gdown --folder https://drive.google.com/drive/folders/17wCFP9c0uybhqYIeDsA9bblaycSQ_Ro2
```

#### 方法 2：手动下载

1. 访问 [Google Drive 文件夹](https://drive.google.com/drive/folders/17wCFP9c0uybhqYIeDsA9bblaycSQ_Ro2?usp=drive_link)
2. 下载单个 `.pkl` 文件
3. 放到 `./path/to/your/logs/pretrained/`

### 2.3 验证下载

检查文件大小以确保下载完整：
```bash
ls -lh ./path/to/your/logs/pretrained/
# 应该看到：
# darcy_teacher.pkl (213 MB)
# darcy_pidm.pkl (213 MB)
# darcy_distilled_4step.pkl (426 MB)
# 等等
```

---

## 3. 网络架构说明

我们主要考虑 **SongUNet** 作为扩散模型的骨干网络，该架构改编自 DDPM++ / NCSN++ 的设计。

**网络类型**: U-Net 型扩散模型骨干网络

**默认配置** (DDPMPP 预设):
- **基础通道数**: 128
- **通道倍数**: [2, 2, 2]（3个分辨率级别：32 → 16 → 8 → 4）
- **分辨率级数**: 4 层（从原始分辨率逐步下采样）
- **每层残差块**: 4 个 UNetBlock
- **自注意力**: 在 16×16 分辨率处应用
- **输入/输出通道**: 取决于 PDE 类型（标量场为 1，向量场可为 2 或更多）
- **时间嵌入**: 位置编码（Positional Embedding）
- **Dropout 率**: 0.10
- **总参数量**: ~55.73 百万（以 32×32 分辨率、单通道为例）

**架构细节**:
1. **Encoder（编码器）**: 逐步下采样，提取多尺度特征
2. **Decoder（解码器）**: 逐步上采样，恢复分辨率，使用 skip connections
3. **Time Embedding**: 将扩散时步 $t$ 映射到高维嵌入
4. **Self-Attention Block**: 在瓶颈层（最低分辨率）应用，捕捉全局依赖关系

---

## 4. 快速工作流

本项目支持 5 种方法，按照推荐顺序：

| 方法 | 类型 | 是否需要训练 | 依赖 | 文档链接 |
|------|------|------------|------|---------|
| **EDM (Teacher)** | 标准扩散模型 | ✓ 需要 | - | [Darcy](1_Darcy_Flow_instruct.md) 等 |
| **PIDM** | 物理约束 EDM | ✓ 需要 | - | [Darcy](1_Darcy_Flow_instruct.md) 等 |
| **Phys-Instruct** | 物理引导蒸馏 | ✓ 需要 | EDM Teacher | [Darcy](1_Darcy_Flow_instruct.md) 等 |
| **DiffusionPDE** | 推理时物理引导 | ✗ 仅推理 | EDM Teacher | [Darcy](1_Darcy_Flow_instruct.md) 等 |
| **CoCoGen** | DiffusionPDE 增强版 | ✗ 仅推理 | EDM Teacher | [Darcy](1_Darcy_Flow_instruct.md) 等 |

---

## 5. 核心方法说明

### 5.1 EDM (Elucidating the Design Space)

**目的**: 训练一个标准的无条件扩散模型作为 Teacher。

**脚本**: `edm_train.py`

**基本命令** (以 Darcy 为例):
```bash
torchrun --standalone --nproc_per_node=2 edm_train.py \
    --outdir=./path/to/your/logs/darcy_edm_teacher \
    --data=./path/to/your/data/Darcy-merged/ \
    --arch=ddpmpp \
    --batch=64 \
    --duration=200 \
    --ema=0.05
```

**关键参数**:
- `--data`: 数据路径（需要预处理为 .npy 或 .zip 格式）
- `--batch`: 总 batch size
- `--duration`: 训练时长（单位：百万张图片）。`200` 表示约 200M 样本
- `--ema`: EMA 衰减系数，通常 0.05

**输出**: `./path/to/your/logs/darcy_edm_teacher/network-snapshot.pkl` (最终模型)

**预训练模型**: [Google Drive](https://drive.google.com/drive/folders/17wCFP9c0uybhqYIeDsA9bblaycSQ_Ro2?usp=drive_link) 下载 `darcy_edm.pkl` 或 `darcy_teacher.pkl`

---

### 5.2 PIDM (Physics-Informed Diffusion Model)

**目的**: 在训练时加入 PDE 约束的 EDM。

**脚本**: `pidm_train.py`

**基本命令** (以 Darcy 为例):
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

**关键参数**:
- `--pde`: PDE 类型 (`darcy`, `burgers`, `ns`, `poisson`, `helmholtz`)
- `--pde-weight`: PDE Loss 的权重。建议 `1e-4` 左右（过大会导致训练不稳定）

**输出**: `./path/to/your/logs/darcy_pidm/network-snapshot.pkl`

---

### 5.3 Phys-Instruct (物理引导蒸馏) ⭐ 推荐

**目的**: 将 EDM Teacher 蒸馏成 Few-step Generator（1~4 步），同时保持物理准确性。

**脚本**: `fix_t_train.py`

**前置步骤**: 先完成 5.1 训练 EDM Teacher，或从 Google Drive 下载预训练模型。

**基本命令** (以 Darcy 为例):
```bash
torchrun --standalone --nproc_per_node=2 fix_t_train.py \
    --outdir=./path/to/your/logs/darcy_phys_instruct \
    --data=./path/to/your/data/Darcy-merged/ \
    --pde=darcy \
    --pde_loss_scaling=5e-3 \
    --init_sigma=1.5 \
    --edm_sigma_min=0.02 \ 
    --edm_model=darcy \
    --arch=ddpmpp \
    --batch=32 \
    --duration=20 \
    --num_step=4
```

**关键参数**:
- `--pde`: PDE 类型
- `--pde_loss_scaling`: PDE Loss 权重（见各 PDE 文档推荐值）
- `--edm_model`: Teacher 模型路径（`.pkl` 文件）的key
- `--duration`: 蒸馏训练时长，通常 10~20M
- `--num_step`: 目标采样步数（1~4）

**输出**: `./path/to/your/logs/darcy_phys_instruct/network-snapshot.pkl` (Few-step Generator)

**性能**: 相比 EDM 200 步采样，**加速 50~200 倍**，精度无损。

---

### 5.4 DiffusionPDE

**目的**: 使用 EDM Teacher 进行采样时，每步都加入 PDE 梯度引导。无需额外训练。

**脚本**: `sample_eval.py`

**基本命令** (以 Darcy Flow 为例):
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

**关键参数**:
- `--pkl`: Teacher 模型路径
- `--pde`: PDE 类型
- `--num_steps`: 采样步数（200 推荐用于 DiffusionPDE）
- `--zeta_pde`: PDE 梯度引导权重（通常 0.01~0.1）
- `--pde_ratio`: 何时开始加入 PDE 引导（0.8 表示后 20% 的步数）
- `--samples`: 生成样本数

**输出**: `.mat` 文件包含生成的样本

**配置文件**: 亦可使用 `./path/to/your/configs/sample_eval_diffusionpde.yaml`

---

### 5.5 CoCoGen

**目的**: 基于 DiffusionPDE 结果，额外加入几步纯 PDE 优化。

**脚本**: `sample_eval.py`

**基本命令** (以 Darcy 为例):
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

**关键参数**:
- 基本参数同 DiffusionPDE
- `--co_step`: 额外细化步数（通常 5~20）

**性能提升**: CoCoGen 通常比 DiffusionPDE 降低 10~20% 的 PDE 残差。

**配置文件**: `configs/sample_eval_cocogen.yaml`

---

## 5. 通用参数说明

| 参数 | 说明 | 推荐值 |
|------|------|--------|
| `--outdir` | 训练结果输出目录 | `./logs/...` |
| `--data` | 数据集路径 | `./data/PDE-merged/` |
| `--arch` | 网络架构 | `ddpmpp` (推荐) |
| `--batch` | 总 Batch Size | 64 或 128 |
| `--batch-gpu` | 单卡 Batch Size 限制 | 32 或 64 |
| `--lr` | 学习率 | 1e-4 或自动调整 |
| `--duration` | 训练时长 (单位: Mimg) | 200 (EDM/PIDM), 10~20 (Phys-Instruct) |
| `--tick` | 多少 Kimg 后打印一次进度 | 50 |
| `--snap` | 多少 ticks 后保存一次 checkpoint | 50 |

---

## 6. 评估指标

生成的样本通过 PDE 残差 (Residual Error) 评估。

$$\text{RMSE} = \sqrt{\frac{1}{N} \sum_{i=1}^N \| \mathcal{F}(u_i) \|^2}$$

其中 $\mathcal{F}$ 是 PDE 算子，$u_i$ 是生成的样本。具体计算在 `guidance/pde.py` 实现。

---

## 7. 详细使用指南

每种 PDE 的数据生成、超参调整、结果解读见对应文档：

- [**Darcy Flow**](1_Darcy_Flow_instruct.md)
- [**Poisson Equation**](2_Poisson_Equation_instruct.md)
- [**Navier-Stokes**](3_Navier_Stokes_instruct.md)
- [**Burgers Equation**](4_Burgers_Equation_instruct.md)
- [**Inhomogeneous Helmholtz**](5_Inhomogeneous_Helmholtz_instruct.md)
