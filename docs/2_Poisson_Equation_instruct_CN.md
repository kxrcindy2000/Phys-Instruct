[English Version](2_Poisson_Equation_instruct.md) | [中文版本](2_Poisson_Equation_instruct_CN.md)

# Poisson 方程实验指导

## 0. 快速导航

- **新手建议**: 首先阅读 [0_ReadMeFirst.md](0_ReadMeFirst.md) 了解 5 种方法的基本概念。
- **本文档结构**: 数据生成 → 各方法训练/推理 → 结果对比

---

## 1. 问题背景与数据生成

### 1.1 物理方程
Poisson 方程是经典的椭圆型偏微分方程:

$$
-\Delta u(x) = f(x), \quad x \in \Omega = [0,1]^2
$$

其中 $f(x)$ 是源项。边界条件：Dirichlet 边界条件 $u(x)=0$ 在 $\partial \Omega$ 上。

### 1.2 数据生成 (MATLAB)

#### 步骤 1: 运行 MATLAB 生成脚本
```bash
cd gen_data/static
matlab -batch "generate_poisson"
```

脚本参数（在 `generate_poisson.m` 中修改）:
- `N = 10000`: 样本数
- `S = 32`: 分辨率（32 推荐）
- GRF 参数: `alpha=2, tau=3`

输出: `.mat` 文件包含:
- `f_data`: 源项 (N, S, S)
- `phi_data`: 解 (N, S, S)

#### 步骤 2: 转换为 Python 格式
将 MATLAB 生成的 `.mat` 数据转换为 numpy 格式并归一化。

```python
# 示例脚本 (convert_poisson.py)
import scipy.io as sio
import numpy as np
import os

mat = sio.loadmat('./path/to/your/poisson_data.mat')
f_data = mat['f_data']  # (N, S, S)
phi_data = mat['phi_data']

# 归一化到 [-1, 1]
f_norm = (f_data - f_data.mean()) / (f_data.std() + 1e-6)
phi_norm = (phi_data - phi_data.mean()) / (phi_data.std() + 1e-6)

# 合并为 (N, S, S, 2) 格式
combined = np.stack([f_norm, phi_norm], axis=-1).astype(np.float32)

# 保存
os.makedirs('./path/to/your/data/Poisson-merged/', exist_ok=True)
for i in range(combined.shape[0]):
    np.save(f'./path/to/your/data/Poisson-merged/poisson_{i}.npy', combined[i])
```

**输出检查**:
```bash
ls -lh ./path/to/your/data/Poisson-merged/ | head -10
# 应该看到 10000 个 .npy 文件
```

---

## 2. 方法训练与推理

### 2.1 EDM (Teacher Model) 训练

#### 命令:
```bash
torchrun --standalone --nproc_per_node=2 edm_train.py \
    --outdir=./path/to/your/logs/poisson_edm \
    --data=./path/to/your/data/Poisson-merged/ \
    --arch=ddpmpp \
    --batch=64 \
    --batch-gpu=32 \
    --duration=200 \
    --ema=0.05 \
    --tick=10 \
    --snap=50
```

#### 关键参数:
- `--data`: 数据目录（包含 poisson_*.npy 文件）
- `--batch`: 总 batch size = 64（2 卡 × 32）
- `--duration`: 训练约 200M 图片（需 12~24 小时，取决于 GPU）
- `--ema`: EMA 衰减，0.05 是标准值
- `--snap`: 每 50 个 ticks（500K 图片）保存一次 checkpoint

#### 输出:
- 最终模型: `./path/to/your/logs/poisson_edm/network-snapshot.pkl`
- 中间 checkpoints: `./path/to/your/logs/poisson_edm/network-*.pkl`

---

### 2.2 PIDM (Physics-Informed Diffusion) 训练

#### 命令:
```bash
torchrun --standalone --nproc_per_node=2 pidm_train.py \
    --outdir=./path/to/your/logs/poisson_pidm \
    --data=./path/to/your/data/Poisson-merged/ \
    --pde=poisson \
    --pde-weight=1e-4 \
    --arch=ddpmpp \
    --batch=64 \
    --batch-gpu=32 \
    --duration=200 \
    --ema=0.05
```

#### 关键参数:
- `--pde`: 指定 PDE 类型为 `poisson`
- `--pde-weight`: PDE Loss 权重。**重要**: 设置过大（>1e-3）会导致训练不稳定。推荐 `1e-4`。

#### PDE 实现:
`guidance/pde.py` 中的 `PoissonResidual` 类计算:
$$
\text{residual} = \| \Delta u + f \|^2
$$
使用有限差分算子。

#### 训练监控:
训练日志会显示 `pde_loss` 和 `main_loss`。两者都应稳定下降。

#### 输出:
- `./path/to/your/logs/poisson_pidm/network-snapshot.pkl`

---

### 2.3 Phys-Instruct 蒸馏训练 ⭐

#### 前置条件:
- EDM Teacher 模型（`./path/to/your/logs/poisson_edm/network-snapshot.pkl`）
- 数据预处理完成

#### 命令:
```bash
torchrun --standalone --nproc_per_node=2 fix_t_train.py \
    --outdir=./path/to/your/logs/poisson_phys_instruct \
    --data=./path/to/your/data/Poisson-merged/ \
    --pde=poisson \
    --pde_loss_scaling=1e-3 \
    --init_sigma=1.5 \
    --edm_sigma_min=0.02 \ 
    --edm_model=poisson \
    --arch=ddpmpp \
    --batch=32 \
    --batch-gpu=16 \
    --duration=20 \
    --num_step=4 \
    --tick=5 \
    --snap=10
```

#### 关键参数:
- `--edm_model`: Teacher 模型路径的key（必需）
- `--pde_loss_scaling`: PDE Loss 权重，Poisson 推荐 `1e-3`
- `--duration`: 蒸馏通常只需 10~20M 图片

#### 训练时间:
约 4~8 小时（2× A100 GPUs）

#### 输出:
- 最终模型: `./path/to/your/logs/poisson_phys_instruct/network-snapshot.pkl`

---

### 2.4 评估方法: DiffusionPDE

#### 前置条件:
- EDM Teacher 模型

#### 命令:
```bash
python sample_eval.py \
    --pkl=./path/to/your/logs/poisson_edm/network-snapshot.pkl \
    --pde=poisson \
    --num_steps=200 \
    --init_sigma=80 \
    --zeta_pde=0.01 \
    --pde_ratio=0.8 \
    --samples=1280 \
    --batch=64 \
    --save_mat=./path/to/your/poisson_diffusionpde.mat \
    --save_panel=./path/to/your/poisson_diffusionpde.png
```

#### 关键参数:
- `--num_steps`: 采样步数（DiffusionPDE 推荐 200）
- `--init_sigma`: 初始噪声标准差，80 用于高噪声初始化
- `--zeta_pde`: PDE 梯度引导权重（0.01~0.1 范围，0.01 是平衡值）
- `--pde_ratio`: 何时开始引导（0.8 表示最后 20% 的步骤）
- `--samples`: 样本数量（1280 推荐用于评估）

#### 输出:
- `.mat` 文件: 生成的样本和 PDE 残差
- `.png` 文件: 可视化热图

---

### 2.5 评估方法: CoCoGen

#### 命令:
```bash
python sample_eval.py \
    --pkl=./path/to/your/logs/poisson_edm/network-snapshot.pkl \
    --pde=poisson \
    --num_steps=200 \
    --init_sigma=80 \
    --zeta_pde=0.01 \
    --pde_ratio=0.8 \
    --co_step=10 \
    --samples=1280 \
    --batch=64 \
    --save_mat=./path/to/your/poisson_cocogen.mat
```

#### 关键参数:
- 基本参数与 DiffusionPDE 相同
- `--co_step`: 额外细化步数（推荐 10）

#### 性能:
通常相比 DiffusionPDE 减少 10~20% 的 PDE 残差。

---

### 2.6 Phys-Instruct 推理

#### 使用训练好的少步模型:
```bash
python sample_eval.py \
    --pkl=./path/to/your/logs/poisson_phys_instruct/network-snapshot.pkl \
    --pde=poisson \
    --num_steps=4 \
    --init_sigma=1.5 \
    --samples=1280 \
    --batch=64 \
    --save_mat=./path/to/your/poisson_phys_instruct.mat
```

#### 关键参数:
- `--num_steps`: 设置为 4（或训练目标步数）
- `--init_sigma`: 1.5（Phys-Instruct 使用较低的初始噪声）

#### 性能:
- **速度**: 4 步 vs EDM 200 步 = **50× 加速**
- **精度**: PDE 残差与 DiffusionPDE/CoCoGen 相当

---

## 3. 结果解读

生成的 `.mat` 文件包含:
- `all_gen`: 生成的样本 (N, 32, 32, 2)
  - 通道 0: 生成的源 $f$
  - 通道 1: 生成的解 $u$
- `pde_residual`: 对应的 PDE 残差值

---

## 4. Poisson 特定注意事项

### 4.1 数据归一化
与 Darcy 不同，Poisson 通常具有:
- 源 $f$: 振幅变化的高斯随机场
- 解 $u$: 取决于 $f$ 和边界条件

确保归一化保持 $f$ 和 $u$ 之间的相对尺度。

### 4.2 边界条件处理
模型从训练数据中学习隐式边界条件。确保:
- 所有训练样本在边界上满足 $u=0$
- 网络架构保持此约束（或使用后处理）

---

## 5. FAQ

**Q: 如何加速训练？**
- 增加 GPU 数量（`--nproc_per_node=4`）
- 减少 batch size 以获得更好的并行性

**Q: 内存不足？**
- 减少 `--batch` 和 `--batch-gpu`
- 使用梯度检查点

**Q: PDE 残差没有下降？**
- 检查 `--pde_loss_scaling`（尝试 1e-2 或 5e-3）
- 验证数据归一化正确

**Q: MATLAB 脚本错误？**
- 确保 MATLAB 版本 ≥ R2020a
- 检查是否安装了 GRF 生成库
