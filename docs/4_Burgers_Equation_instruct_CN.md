[English Version](4_Burgers_Equation_instruct.md) | [中文版本](4_Burgers_Equation_instruct_CN.md)

# Burgers 方程实验指导

## 0. 快速导航

- **新手建议**: 首先阅读 [0_ReadMeFirst.md](0_ReadMeFirst.md) 了解 5 种方法的基本概念。
- **本文档结构**: 数据生成 → 各方法训练/推理 → 结果对比

---

## 1. 问题背景与数据生成

### 1.1 物理方程
一维 Burgers 方程是结合对流和扩散的非线性 PDE:

$$
\partial_t u + u \partial_x u = \nu \partial_{xx} u
$$

其中：
- $u(x,t)$ 是解（速度场）
- $\nu$ 是粘性系数
- 非线性项 $u \partial_x u$ 代表对流
- 线性项 $\nu \partial_{xx} u$ 代表扩散

### 1.2 时空形式
虽然 Burgers 是一维 PDE，我们在**时空图**上训练扩散模型作为二维图像:
- **X 轴**: 空间坐标 $x \in [0, 1]$
- **Y 轴**: 时间坐标 $t \in [0, T]$
- **像素值**: 解 $u(x,t)$

这种形式允许模型同时学习整个解轨迹。

### 1.3 数据生成步骤

#### 步骤 1: 使用 MATLAB 生成原始数据
```bash
cd gen_data/burgers
matlab -batch "gen_burgers1"
```

**MATLAB 脚本详情** (`gen_burgers1.m`):
- **方法**: 谱方法或有限差分方法
- **空间分辨率**: 128 点（默认）
- **时间分辨率**: 128 时间步（默认）
- **粘性**: $\nu = 0.01$（默认，可调）
- **初始条件**: 随机高斯或正弦扰动
- **输出**: `.mat` 文件包含时空数据

**参数修改**:
```matlab
% 在 gen_burgers1.m 中
N_spatial = 128;   % 空间分辨率
N_temporal = 128;  % 时间分辨率
nu = 0.01;         % 粘性
N_samples = 10000; % 样本数
T_final = 1.0;     % 最终时间
```

#### 步骤 2: 数据预处理和格式转换
将 MATLAB 数据转换为 numpy 格式以供 PyTorch 训练。

```python
# 示例预处理脚本 (preprocess_burgers.py)
import scipy.io as sio
import numpy as np
import os

# 加载 MATLAB 数据
mat = sio.loadmat('./path/to/your/burgers_raw_data.mat')
u_data = mat['u_data']  # (N_samples, N_spatial, N_temporal)

# 确保正确形状: (N, 128, 128)
print(f"原始形状: {u_data.shape}")

# 归一化到 [-1, 1] 范围
# Burgers 解通常在 [-1, 2] 范围内
u_min = u_data.min()
u_max = u_data.max()
u_norm = 2 * (u_data - u_min) / (u_max - u_min + 1e-8) - 1

# 替代方案: Z-score 归一化
# u_mean = u_data.mean()
# u_std = u_data.std()
# u_norm = (u_data - u_mean) / (u_std + 1e-8)
# u_norm = np.clip(u_norm, -3, 3) / 3  # 裁剪并映射到 [-1, 1]

# 添加通道维度: (N, 128, 128) -> (N, 128, 128, 1)
u_norm = u_norm[:, :, :, np.newaxis].astype(np.float32)

# 保存
os.makedirs('./path/to/your/data/Burgers-merged/', exist_ok=True)
for i in range(u_norm.shape[0]):
    np.save(f'./path/to/your/data/Burgers-merged/burgers_{i:05d}.npy', u_norm[i])

print(f"已保存 {len(u_norm)} 个样本到 ./path/to/your/data/Burgers-merged/")
print(f"数据范围: [{u_norm.min():.3f}, {u_norm.max():.3f}]")
```

**输出检查**:
```bash
ls -lh data/Burgers-merged/ | head -10
# 应该看到 N_samples 个 .npy 文件，每个 (128, 128, 1)
```

---

## 2. 方法训练与推理

### 2.1 EDM (Teacher Model) 训练

#### 命令:
```bash
torchrun --standalone --nproc_per_node=2 edm_train.py \
    --outdir=./path/to/your/logs/burgers_edm \
    --data=./path/to/your/data/Burgers-merged/ \
    --arch=ddpmpp \
    --batch=64 \
    --batch-gpu=32 \
    --duration=200 \
    --ema=0.05 \
    --tick=10 \
    --snap=50
```

#### 关键参数:
- `--data`: 数据目录（包含 burgers_*.npy 文件）
- `--batch`: 总 batch size = 64（2 卡 × 32）
- `--duration`: 训练约 200M 图片（128×128 分辨率需 20~40 小时）
- `--ema`: EMA 衰减，0.05 标准
- `--snap`: 每 50 个 ticks 保存 checkpoint

#### 训练注意事项:
- 128×128 分辨率比 32×32（Darcy）或 64×64（NS）需要更多内存
- 如果内存有限，可能需要减少 `--batch-gpu`
- 由于空间维度较大，训练时间较长

#### 输出:
- 最终模型: `./path/to/your/logs/burgers_edm/network-snapshot.pkl`
- 中间 checkpoints: `./path/to/your/logs/burgers_edm/network-*.pkl`

---

### 2.2 PIDM (Physics-Informed Diffusion) 训练

#### 命令:
```bash
torchrun --standalone --nproc_per_node=2 pidm_train.py \
    --outdir=./path/to/your/logs/burgers_pidm \
    --data=./path/to/your/data/Burgers-merged/ \
    --pde=burgers \
    --pde-weight=1e-4 \
    --arch=ddpmpp \
    --batch=64 \
    --batch-gpu=32 \
    --duration=200 \
    --ema=0.05
```

#### 关键参数:
- `--pde`: 指定 PDE 类型为 `burgers`
- `--pde-weight`: PDE Loss 权重。推荐 `1e-4`。Burgers 非线性使更高权重不稳定。

#### PDE 实现:
`guidance/pde.py` 中的 `BurgersResidual` 类计算:
$$
\text{residual} = \| \partial_t u + u \partial_x u - \nu \partial_{xx} u \|^2
$$

实现使用时空网格上的有限差分:
- **时间导数**: $\partial_t u \approx \frac{u_{i,j+1} - u_{i,j-1}}{2\Delta t}$
- **空间导数**: $x$ 方向的中心差分
- **边界处理**: 周期或零梯度

#### 训练监控:
- `pde_loss`: 初始预热后应稳定下降
- 注意振荡表明不稳定（减少 `--pde-weight`）
- 非线性项 $u \partial_x u$ 可能导致梯度尖峰

#### 输出:
- `./path/to/your/logs/burgers_pidm/network-snapshot.pkl`

---

### 2.3 Phys-Instruct 蒸馏训练 ⭐

#### 前置条件:
- EDM Teacher 模型（`./path/to/your/logs/burgers_edm/network-snapshot.pkl`）
- 数据预处理完成

#### 命令:
```bash
torchrun --standalone --nproc_per_node=2 fix_t_train.py \
    --outdir=./path/to/your/logs/burgers_phys_instruct \
    --data=./path/to/your/data/Burgers-merged/ \
    --pde=burgers \
    --pde_loss_scaling=1e-3 \
    --init_sigma=1.5 \
    --edm_sigma_min=0.02 \ 
    --edm_model=burgers \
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
- `--pde_loss_scaling`: PDE Loss 权重，Burgers 推荐 `1e-3`（介于 Darcy 和 NS 之间的中间值）
- `--duration`: Burgers 典型需要 15~25M 图片

#### 为什么 Burgers 使用 1e-3？
- Burgers 具有中等解幅度（介于 Darcy 和 NS 之间）
- 非线性需要仔细平衡 PDE loss
- 过高: 由于非线性项导致训练不稳定
- 过低: 物理引导不足

#### 训练时间:
约 8~12 小时（2× A100 GPUs）

#### 输出:
- 最终模型: `./path/to/your/logs/burgers_phys_instruct/network-snapshot.pkl`

---

### 2.4 评估方法: DiffusionPDE

#### 前置条件:
- EDM Teacher 模型

#### 命令:
```bash
python sample_eval.py \
    --pkl=./path/to/your/logs/burgers_edm/network-snapshot.pkl \
    --pde=burgers \
    --num_steps=200 \
    --init_sigma=80 \
    --zeta_pde=0.01 \
    --pde_ratio=0.8 \
    --samples=1280 \
    --batch=64 \
    --save_mat=./path/to/your/burgers_diffusionpde.mat \
    --save_panel=./path/to/your/burgers_diffusionpde.png
```

#### 关键参数:
- `--num_steps`: DiffusionPDE 200 步
- `--init_sigma`: 80 用于高噪声初始化
- `--zeta_pde`: 对 Burgers 来说 0.01 是平衡的
- `--pde_ratio`: 0.8（最后 20% 步骤的引导）
- `--samples`: 1280 用于评估

#### 引导行为:
- 在每个采样步骤计算 $\nabla_u \text{Residual}$
- 引导时空图朝向物理一致的解
- 特别有效于确保:
  - 激波在正确位置形成
  - 平滑衰减区域匹配粘性耗散
  - 时间演化一致性

#### 输出:
- `.mat` 文件: 生成的时空解和残差
- `.png` 文件: $u(x,t)$ 热图的可视化

---

### 2.5 评估方法: CoCoGen

#### 命令:
```bash
python sample_eval.py \
    --pkl=./path/to/your/logs/burgers_edm/network-snapshot.pkl \
    --pde=burgers \
    --num_steps=200 \
    --init_sigma=80 \
    --zeta_pde=0.01 \
    --pde_ratio=0.8 \
    --co_step=10 \
    --samples=1280 \
    --batch=64 \
    --save_mat=./path/to/your/burgers_cocogen.mat
```

#### 关键参数:
- 基本参数与 DiffusionPDE 相同
- `--co_step`: 10 个额外细化步骤

#### CoCoGen 对 Burgers 的优势:
- 迭代细化有助于锐化激波前沿
- 减少数值扩散伪影
- 改善边界条件的满足

#### 性能:
通常相比 DiffusionPDE 实现 12~18% 残差减少。

---

### 2.6 Phys-Instruct 推理

#### 使用训练好的少步模型:
```bash
python sample_eval.py \
    --pkl=./path/to/your/logs/burgers_phys_instruct/network-snapshot.pkl \
    --pde=burgers \
    --num_steps=4 \
    --init_sigma=1.5 \
    --samples=1280 \
    --batch=64 \
    --save_mat=./path/to/your/burgers_phys_instruct_4step.mat
```

#### 关键参数:
- `--num_steps`: 4（或训练目标）
- `--init_sigma`: 1.5（少步使用较低噪声）

#### 性能:
- **速度**: 4 步 vs EDM 200 步 = **50× 加速**
- **精度**: PDE 残差与 DiffusionPDE/CoCoGen 相当
- **激波保持**: 成功捕获激波动力学

---

## 3. 结果解读

生成的 `.mat` 文件包含:
- `all_gen`: 生成的时空解 (N, 128, 128, 1)
- `pde_residual`: 对应的 PDE 残差

#### 物理检查:
- **激波形成**: 陡峭梯度应正确形成和传播
- **平滑性**: 远离激波，解应该平滑
- **时间一致性**: 无时间不连续或振荡

#### 可视化技巧:
```python
import matplotlib.pyplot as plt
import numpy as np

# 加载生成的数据
data = scipy.io.loadmat('./path/to/your/burgers_phys_instruct_4step.mat')
u_gen = data['all_gen'][0, :, :, 0]  # 第一个样本

# 绘制时空图
plt.figure(figsize=(10, 6))
plt.imshow(u_gen.T, aspect='auto', origin='lower', cmap='RdBu_r',
           extent=[0, 1, 0, 1])
plt.colorbar(label='u(x,t)')
plt.xlabel('空间 (x)')
plt.ylabel('时间 (t)')
plt.title('Burgers 解: 时空图')
plt.show()

# 绘制时间切片
fig, axes = plt.subplots(1, 4, figsize=(16, 4))
times = [0, 42, 85, 127]  # 不同时间步
for ax, t in zip(axes, times):
    ax.plot(u_gen[:, t])
    ax.set_title(f't = {t/128:.2f}')
    ax.set_xlabel('x')
    ax.set_ylabel('u')
    ax.grid(True)
plt.tight_layout()
plt.show()
```

---

## 4. Burgers 特定注意事项

### 4.1 激波形成和传播
- **无粘 Burgers**（$\nu = 0$）: 激波不连续形成
- **粘性 Burgers**（$\nu > 0$）: 激波有有限宽度 $\sim \sqrt{\nu t}$
- 模型必须学习正确的激波速度: $v_{shock} = \frac{u_L + u_R}{2}$

### 4.2 Cole-Hopf 变换
Burgers 方程可通过 Cole-Hopf 变换线性化:
$$
u = -2\nu \frac{\partial_x \phi}{\phi}, \quad \partial_t \phi = \nu \partial_{xx} \phi
$$

这将 Burgers 变换为热方程。然而，我们直接在 $u$ 上训练以保持通用性。

### 4.3 数值考虑
- **空间离散化**: 中心差分通常足够
- **激波捕获**: 模型从数据中隐式学习激波结构
- **CFL 条件**: 确保数据生成使用稳定的时间步进

### 4.4 时空 vs 顺序预测
- **我们的方法**: 将整个 $(x,t)$ 演化视为单个二维图像
- **替代方案**: 从 $u(t)$ 自回归预测 $u(t+\Delta t)$
- 时空形式更稳定且更快

---

## 5. FAQ

**Q: 如何加速训练？**
- 使用更多 GPU（`--nproc_per_node=4`）- 对 128×128 必不可少
- 混精度训练（如果支持）

**Q: 内存不足？**
- 将 `--batch-gpu` 减少到 16 或 24
- 将 `--batch` 减少到 32
- 使用梯度累积

**Q: PDE 残差没有下降？**
- 检查 `--pde_loss_scaling`（尝试 5e-4 或 2e-3）
- 验证归一化保持解范围
- 确保残差计算中的 $\nu$ 与数据生成匹配

**Q: 生成的激波太平滑？**
- 稍微增加 PDE loss 权重
- 检查训练数据是否有足够的激波示例
- 验证数据生成使用了适当的 $\nu$（不太大）

**Q: 时间演化看起来不真实？**
- 确保数据生成中的时间离散化稳定
- 检查边界条件（周期 vs Dirichlet）
- 验证预处理期间无数据损坏

**Q: 与二维问题的区别？**
- Burgers 是一维但可视化为二维时空
- Y 轴是时间，不是第二空间维度
- 残差计算包括时间导数
