[English Version](3_Navier_Stokes_instruct.md) | [中文版本](3_Navier_Stokes_instruct_CN.md)

# Navier-Stokes 方程实验指导

## 0. 快速导航

- **新手建议**: 首先阅读 [0_ReadMeFirst.md](0_ReadMeFirst.md) 了解 5 种方法的基本概念。
- **本文档结构**: 数据生成 → 各方法训练/推理 → 结果对比

---

## 1. 问题背景与数据生成

### 1.1 物理方程
我们关注二维不可压缩 Navier-Stokes 方程（涡度-流函数形式）:

$$
\begin{align}
\partial_t \omega + u \cdot \nabla \omega &= \nu \Delta \omega + f \\
\nabla \cdot u &= 0
\end{align}
$$

其中：
- $\omega$ 是涡度
- $u$ 是速度场
- $\nu$ 是粘性系数
- $f$ 是外力项
- 不可压缩约束 $\nabla \cdot u = 0$ 在涡度形式中自动满足

### 1.2 数据生成步骤

#### 步骤 1: 使用伪谱法生成原始数据
代码位于 `gen_data/non-bounded-ns/`。

```bash
cd gen_data/non-bounded-ns
python ns_2d.py
```

**脚本详情**:
- **方法**: 伪谱法（Pseudo-Spectral Method）实现高精度时间积分
- **分辨率**: 64×64（默认）
- **时间演化**: 从初始条件求解到稳态或周期状态
- **输出**: 涡度场序列

**参数修改**（在 `ns_2d.py` 中）:
```python
# 关键参数
N = 64          # 空间分辨率
T = 50          # 最终时间
dt = 0.001      # 时间步长
nu = 0.001      # 粘性
n_samples = 10000  # 生成样本数
```

#### 步骤 2: 数据预处理
生成的数据需要转换为 numpy 格式，进行适当切片和归一化。

```python
# 示例预处理脚本 (preprocess_ns.py)
import numpy as np
import h5py
import os

# 加载原始数据（假设 ns_2d.py 输出的是 .h5 格式）
with h5py.File('./path/to/your/ns_raw_data.h5', 'r') as f:
    vorticity = f['vorticity'][:]  # (N_samples, 64, 64, T_steps)

# 选择特定时间快照或稳态
# 对于训练，通常使用最终稳态或周期快照
data_snapshots = vorticity[:, :, :, -1]  # 取最终状态 (N_samples, 64, 64)

# 归一化到 [-1, 1] 范围
vorticity_mean = data_snapshots.mean()
vorticity_std = data_snapshots.std()
data_norm = (data_snapshots - vorticity_mean) / (vorticity_std + 1e-8)
data_norm = np.clip(data_norm, -3, 3)  # 裁剪异常值
data_norm = (data_norm + 3) / 3 - 1    # 映射到 [-1, 1]

# 保存为单独的 .npy 文件
os.makedirs('./path/to/your/data/NS-merged/', exist_ok=True)
for i in range(data_norm.shape[0]):
    # 添加通道维度: (64, 64) -> (64, 64, 1)
    sample = data_norm[i, :, :, np.newaxis].astype(np.float32)
    np.save(f'./path/to/your/data/NS-merged/ns_{i:05d}.npy', sample)

print(f"已保存 {len(data_norm)} 个样本到 ./path/to/your/data/NS-merged/")
```

**输出检查**:
```bash
ls -lh ./path/to/your/data/NS-merged/ | head -10
# 应该看到 N_samples 个 .npy 文件，每个 (64, 64, 1)
```

---

## 2. 方法训练与推理

### 2.1 EDM (Teacher Model) 训练

#### 命令:
```bash
torchrun --standalone --nproc_per_node=2 edm_train.py \
    --outdir=./path/to/your/logs/ns_edm \
    --data=./path/to/your/data/NS-merged/ \
    --arch=ddpmpp \
    --batch=64 \
    --batch-gpu=32 \
    --duration=200 \
    --ema=0.05 \
    --tick=10 \
    --snap=50
```

#### 关键参数:
- `--data`: 数据目录（包含 ns_*.npy 文件）
- `--batch`: 总 batch size = 64（2 卡 × 32）
- `--duration`: 训练约 200M 图片（对于 64×64 分辨率需 15~30 小时）
- `--ema`: EMA 衰减，0.05 是标准值
- `--snap`: 每 50 个 ticks（500K 图片）保存一次 checkpoint

#### 训练注意事项:
- NS 由于非线性和湍流，比 Darcy 更复杂
- 训练可能需要更长时间或仔细调整超参数
- 监控损失曲线的稳定性

#### 输出:
- 最终模型: `./path/to/your/logs/ns_edm/network-snapshot.pkl`
- 中间 checkpoints: `./path/to/your/logs/ns_edm/network-*.pkl`

---

### 2.2 PIDM (Physics-Informed Diffusion) 训练

#### 命令:
```bash
torchrun --standalone --nproc_per_node=2 pidm_train.py \
    --outdir=./path/to/your/logs/ns_pidm \
    --data=./path/to/your/data/NS-merged/ \
    --pde=ns \
    --pde-weight=1e-4 \
    --arch=ddpmpp \
    --batch=64 \
    --batch-gpu=32 \
    --duration=200 \
    --ema=0.05
```

#### 关键参数:
- `--pde`: 指定 PDE 类型为 `ns`
- `--pde-weight`: PDE Loss 权重。**重要**: NS 涡度值通常较大，因此 `1e-4` 是合适的。避免 >1e-3。

#### PDE 实现:
`guidance/pde.py` 中的 `NSNonboundedResidual` 类计算:
$$
\text{residual} = \| \partial_t \omega + u \cdot \nabla \omega - \nu \Delta \omega \|^2
$$

然而，由于我们在稳态快照上训练，$\partial_t \omega \approx 0$，所以实际上:
$$
\text{residual} = \| u \cdot \nabla \omega - \nu \Delta \omega \|^2
$$

速度 $u$ 通过流函数 $\psi$ 从涡度 $\omega$ 恢复:
$$
\Delta \psi = \omega, \quad u = (-\partial_y \psi, \partial_x \psi)
$$

#### 训练监控:
- `pde_loss`: 由于隐式时间稳态假设，应该比 Darcy 小
- `main_loss`: 扩散损失，应稳定下降
- 两者都应收敛且无振荡

#### 输出:
- `./path/to/your/logs/ns_pidm/network-snapshot.pkl`

---

### 2.3 Phys-Instruct 蒸馏训练 ⭐

#### 前置条件:
- EDM Teacher 模型（`./path/to/your/logs/ns_edm/network-snapshot.pkl`）
- 数据预处理完成

#### 命令:
```bash
torchrun --standalone --nproc_per_node=2 fix_t_train.py \
    --outdir=./path/to/your/logs/ns_phys_instruct \
    --data=./path/to/your/data/NS-merged/ \
    --pde=ns \
    --pde_loss_scaling=1e-4 \
    --init_sigma=1.5 \
    --edm_sigma_min=0.02 \ 
    --edm_model=ns \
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
- `--pde_loss_scaling`: PDE Loss 权重。**注意**: NS 使用 `1e-4`（低于 Darcy 的 `5e-3`），因为涡度幅度较大
- `--duration`: NS 蒸馏通常需要 15~25M 图片

#### 为什么使用较低的 PDE Loss 权重？
- NS 涡度场具有较大的梯度和值
- PDE 残差自然具有较高的幅度
- 较低的权重防止 PDE loss 主导训练

#### 训练时间:
约 6~10 小时（2× A100 GPUs）

#### 输出:
- 最终模型: `./path/to/your/logs/ns_phys_instruct/network-snapshot.pkl`

---

### 2.4 评估方法: DiffusionPDE

#### 前置条件:
- EDM Teacher 模型

#### 命令:
```bash
python sample_eval.py \
    --pkl=./path/to/your/logs/ns_edm/network-snapshot.pkl \
    --pde=ns \
    --num_steps=200 \
    --init_sigma=80 \
    --zeta_pde=50 \
    --pde_ratio=0.8 \
    --samples=1280 \
    --batch=64 \
    --save_mat=./path/to/your/ns_diffusionpde.mat \
    --save_panel=./path/to/your/ns_diffusionpde.png
```

#### 关键参数:
- `--num_steps`: DiffusionPDE 推荐 200 步
- `--init_sigma`: 80 用于高噪声初始化
- `--zeta_pde`: PDE 梯度引导权重（对 NS 来说 50 是平衡值）
- `--pde_ratio`: 0.8 表示在最后 20% 的步骤开始引导
- `--samples`: 1280 用于统计评估

#### 引导行为:
- DiffusionPDE 在每个步骤计算 $\nabla_{\omega} \text{Residual}$
- 引导样本朝向物理一致的涡度场
- 对减少虚假涡度结构特别有效

#### 输出:
- `.mat` 文件: 生成的涡度场和 PDE 残差
- `.png` 文件: 涡度模式的可视化

---

### 2.5 评估方法: CoCoGen

#### 命令:
```bash
python sample_eval.py \
    --pkl=./path/to/your/logs/ns_edm/network-snapshot.pkl \
    --pde=ns \
    --num_steps=200 \
    --init_sigma=80 \
    --zeta_pde=50 \
    --pde_ratio=0.8 \
    --co_step=10 \
    --samples=1280 \
    --batch=64 \
    --save_mat=./path/to/your/ns_cocogen.mat
```

#### 关键参数:
- 基本参数与 DiffusionPDE 相同
- `--co_step`: 推荐 10 个额外细化步骤

#### CoCoGen 对 NS 的优势:
- NS 湍流结构受益于迭代细化
- 额外步骤有助于解析细尺度涡度特征
- 通常相比 DiffusionPDE 实现 15~25% 残差减少

#### 性能:
对于具有复杂涡度模式的高雷诺数流动特别有效。

---

### 2.6 Phys-Instruct 推理

#### 使用训练好的少步模型:
```bash
python sample_eval.py \
    --pkl=./path/to/your/logs/ns_phys_instruct/network-snapshot.pkl \
    --pde=ns \
    --num_steps=4 \
    --init_sigma=1.5 \
    --samples=1280 \
    --batch=64 \
    --save_mat=./path/to/your/ns_phys_instruct_4step.mat
```

#### 关键参数:
- `--num_steps`: 4（或训练目标步数）
- `--init_sigma`: 1.5（少步模型使用较低噪声）

#### 性能:
- **速度**: 4 步 vs EDM 200 步 = **50× 加速**
- **精度**: PDE 残差与 DiffusionPDE/CoCoGen 相当或更好
- **质量**: 保持湍流结构和能量谱

---

## 3. 结果解读

生成的 `.mat` 文件包含:
- `all_gen`: 生成的涡度场 (N, 64, 64, 1)
- `pde_residual`: 对应的 PDE 残差
- 可以使用 colormap 可视化涡度（例如 `plt.imshow(omega, cmap='RdBu')`）

#### 物理检查:
- 涡度应显示有组织的结构（涡旋）
- 无棋盘格模式（表明数值不稳定）
- 根据强迫项，对称/反对称模式

---

## 4. NS 特定注意事项

### 4.1 雷诺数效应
- **低 Re**（$\nu$ 大）: 平滑涡度，更容易学习
- **高 Re**（$\nu$ 小）: 湍流，需要更多训练数据和更长训练时间

### 4.2 伪谱法详情
数据生成使用谱方法，提供:
- **优势**: 高精度，导数的精确处理
- **限制**: 仅周期边界条件
- **混叠**: 在 `ns_2d.py` 中通过 2/3 去混叠规则处理

### 4.3 时间积分
如果生成时间序列数据:
- 使用 4 阶 Runge-Kutta 以保证稳定性
- 确保 CFL 条件: $\text{CFL} = \max(|u|) \frac{dt}{dx} < 0.5$

---

## 5. FAQ

**Q: 如何加速训练？**
- 增加 GPU 数量（`--nproc_per_node=4`）
- NS 由于 64×64 分辨率，从多 GPU 中受益更多

**Q: 64×64 内存不足？**
- 将 `--batch-gpu` 减少到 16 或 24
- 使用梯度累积: `--grad-accum=2`

**Q: PDE 残差没有下降？**
- 检查 `--pde_loss_scaling`（尝试 5e-4 或 2e-4）
- 验证涡度归一化保持梯度
- 确保代码中的粘性 $\nu$ 与训练数据匹配

**Q: 生成的涡度看起来不真实？**
- 检查训练数据是否包含多样的流动模式
- 增加训练时间（`--duration=300` 或更多）
- 验证数据生成中的边界条件

**Q: NSResidual 和 NSNonboundedResidual 的区别？**
- `NSNonboundedResidual`: 用于周期边界（谱方法）
- `NSResidual`: 用于有壁面的有界区域（有限差分）
