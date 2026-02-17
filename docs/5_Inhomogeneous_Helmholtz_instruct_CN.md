[English Version](5_Inhomogeneous_Helmholtz_instruct.md) | [中文版本](5_Inhomogeneous_Helmholtz_instruct_CN.md)

# 非齐次 Helmholtz 方程实验指导

## 0. 快速导航

- **新手建议**: 首先阅读 [0_ReadMeFirst.md](0_ReadMeFirst.md) 了解 5 种方法的基本概念。
- **本文档结构**: 数据生成 → 各方法训练/推理 → 结果对比

---

## 1. 问题背景与数据生成

### 1.1 物理方程
非齐次 Helmholtz 方程出现在声学、电磁学和波传播中:

$$
(\Delta + k^2) u(x) = f(x), \quad x \in \Omega = [0,1]^2
$$

其中：
- $u(x)$ 是解（例如声压、电场）
- $k$ 是波数（与频率相关: $k = 2\pi/\lambda$）
- $f(x)$ 是源项
- 边界条件: 通常为 Dirichlet $u=0$ 或吸收边界条件

### 1.2 波数的意义
- **$k$ 小**: 长波长，平滑解（接近 Poisson）
- **$k$ 大**: 短波长，高度振荡解（具有挑战性）
- **$k^2 < 0$**: 修正 Helmholtz（指数衰减，无振荡）
- **$k^2 > 0$**: 标准 Helmholtz（振荡解）

默认: 我们实验中使用 $k = 1$。

### 1.3 数据生成步骤

#### 步骤 1: 使用 MATLAB 生成原始数据
```bash
cd gen_data/static
matlab -batch "generate_inhom_helmholtz"
```

**MATLAB 脚本详情** (`generate_inhom_helmholtz.m`):
- **方法**: 有限差分或有限元方法
- **分辨率**: 128×128（默认）
- **波数**: $k = 1$（可调）
- **源项**: 随机高斯或点源
- **求解器**: 直接求解器（反斜杠）或迭代（GMRES）
- **输出**: `.mat` 文件包含 $f$ 和 $u$

**参数修改**:
```matlab
% 在 generate_inhom_helmholtz.m 中
N = 128;           % 空间分辨率
k = 1;             % 波数
N_samples = 10000; % 样本数
source_type = 'gaussian';  % 'gaussian', 'point', 或 'random'
```

#### 步骤 2: 数据预处理和格式转换
将 MATLAB 数据转换为 numpy 格式并进行适当归一化。

```python
# 示例预处理脚本 (preprocess_helmholtz.py)
import scipy.io as sio
import numpy as np
import os

# 加载 MATLAB 数据
mat = sio.loadmat('./path/to/your/helmholtz_raw_data.mat')
f_data = mat['f_data']  # 源: (N_samples, 128, 128)
u_data = mat['u_data']  # 解: (N_samples, 128, 128)

print(f"源范围: [{f_data.min():.3e}, {f_data.max():.3e}]")
print(f"解范围: [{u_data.min():.3e}, {u_data.max():.3e}]")

# 独立归一化每个字段到 [-1, 1]
# 重要: Helmholtz 解可以是振荡的，具有正负值

# 方法 1: 最小-最大归一化
f_min, f_max = f_data.min(), f_data.max()
u_min, u_max = u_data.min(), u_data.max()

f_norm = 2 * (f_data - f_min) / (f_max - f_min + 1e-8) - 1
u_norm = 2 * (u_data - u_min) / (u_max - u_min + 1e-8) - 1

# 方法 2: Z-score 归一化（替代）
# f_norm = (f_data - f_data.mean()) / (f_data.std() + 1e-8)
# u_norm = (u_data - u_data.mean()) / (u_data.std() + 1e-8)
# f_norm = np.clip(f_norm, -3, 3) / 3
# u_norm = np.clip(u_norm, -3, 3) / 3

# 合并: (N, 128, 128, 2) 其中通道 0=f, 通道 1=u
combined = np.stack([f_norm, u_norm], axis=-1).astype(np.float32)

# 保存为单独的 .npy 文件
os.makedirs('./path/to/your/data/Helmholtz-merged/', exist_ok=True)
for i in range(combined.shape[0]):
    np.save(f'./path/to/your/data/Helmholtz-merged/helmholtz_{i:05d}.npy', combined[i])

print(f"已保存 {len(combined)} 个样本到 ./path/to/your/data/Helmholtz-merged/")
print(f"归一化 f 范围: [{f_norm.min():.3f}, {f_norm.max():.3f}]")
print(f"归一化 u 范围: [{u_norm.min():.3f}, {u_norm.max():.3f}]")
```

**重要归一化注意事项**:
- Helmholtz 解具有振荡性质（正负值）
- 确保归一化保持零交叉和相位信息
- 避免裁剪可能会移除重要的振荡结构

**输出检查**:
```bash
ls -lh ./path/to/your/data/Helmholtz-merged/ | head -10
# 应该看到 N_samples 个 .npy 文件，每个 (128, 128, 2)
```

---

## 2. 方法训练与推理

### 2.1 EDM (Teacher Model) 训练

#### 命令:
```bash
torchrun --standalone --nproc_per_node=2 edm_train.py \
    --outdir=./path/to/your/logs/helmholtz_edm \
    --data=./path/to/your/data/Helmholtz-merged/ \
    --arch=ddpmpp \
    --batch=64 \
    --batch-gpu=32 \
    --duration=200 \
    --ema=0.05 \
    --tick=10 \
    --snap=50
```

#### 关键参数:
- `--data`: 数据目录（包含 helmholtz_*.npy 文件）
- `--batch`: 总 batch size = 64（2 卡 × 32）
- `--duration`: 训练约 200M 图片（128×128 分辨率需 20~40 小时）
- `--ema`: EMA 衰减，0.05 标准
- `--snap`: 每 50 个 ticks 保存 checkpoint

#### 训练注意事项:
- 具有振荡解的 Helmholtz 对生成模型具有挑战性
- 可能需要比 Poisson 或 Darcy 更长的训练时间
- 注意模式崩溃（所有解看起来相似）
- 振荡模式需要仔细的网络容量

#### 输出:
- 最终模型: `./path/to/your/logs/helmholtz_edm/network-snapshot.pkl`
- 中间 checkpoints: `logs/helmholtz_edm/network-*.pkl`

---

### 2.2 PIDM (Physics-Informed Diffusion) 训练

#### 命令:
```bash
torchrun --standalone --nproc_per_node=2 pidm_train.py \
    --outdir=./path/to/your/logs/helmholtz_pidm \
    --data=./path/to/your/data/Helmholtz-merged/ \
    --pde=helmholtz \
    --pde-weight=1e-4 \
    --arch=ddpmpp \
    --batch=64 \
    --batch-gpu=32 \
    --duration=200 \
    --ema=0.05
```

#### 关键参数:
- `--pde`: 指定 PDE 类型为 `helmholtz`
- `--pde-weight`: PDE Loss 权重。推荐 `1e-4`。由于振荡解，较高值可能不稳定。

#### PDE 实现:
`guidance/pde.py` 中的 `HelmholtzResidual` 类计算:
$$
	ext{residual} = \| \Delta u + k^2 u - f \|^2
$$

实现细节:
- **拉普拉斯算子**: 通过有限差分计算（5 点模板）
- **波数**: 必须匹配数据生成（默认 $k=1$）
- **振荡处理**: 残差自然处理正负值

#### 训练监控:
- `pde_loss`: 由于振荡可能波动更多
- 确保代码中的 $k$ 值与数据生成匹配
- 监控生成样本的正确振荡频率

#### 输出:
- `./path/to/your/logs/helmholtz_pidm/network-snapshot.pkl`

---

### 2.3 Phys-Instruct 蒸馏训练 ⭐

#### 前置条件:
- EDM Teacher 模型（`./path/to/your/logs/helmholtz_edm/network-snapshot.pkl`）
- 数据预处理完成
- **关键**: 确保数据生成和训练之间的 $k$ 值一致

#### 命令:
```bash
torchrun --standalone --nproc_per_node=2 fix_t_train.py \
    --outdir=./path/to/your/logs/helmholtz_phys_instruct \
    --data=./path/to/your/data/Helmholtz-merged/ \
    --pde=helmholtz \
    --pde_loss_scaling=1e-3 \
    --init_sigma=2 \
    --edm_sigma_min=0.02 \ 
    --edm_model=helmholtz \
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
- `--pde_loss_scaling`: PDE Loss 权重，Helmholtz 推荐 `1e-3`
- `--k_max`: 4 表示训练 1~4 步
- `--duration`: Helmholtz 典型需要 20~30M 图片

#### 波数处理:
如果您的数据使用 $k 
eq 1$，可能需要修改 `guidance/pde.py`:
```python
# 在 HelmholtzResidual 类中
self.k = 1.0  # 更改此值以匹配您的数据生成
```

#### 训练时间:
约 10~15 小时（2× A100 GPUs）

#### 输出:
- 最终模型: `./path/to/your/logs/helmholtz_phys_instruct/network-snapshot.pkl`

---

### 2.4 评估方法: DiffusionPDE

#### 前置条件:
- EDM Teacher 模型

#### 命令:
```bash
python sample_eval.py \
    --pkl=./path/to/your/logs/helmholtz_edm/network-snapshot.pkl \
    --pde=helmholtz \
    --num_steps=200 \
    --init_sigma=80 \
    --zeta_pde=1e-4 \
    --pde_ratio=0.8 \
    --samples=1280 \
    --batch=64 \
    --save_mat=./path/to/your/res/helmholtz_diffusionpde.mat \
    --save_panel=./path/to/your/res/helmholtz_diffusionpde.png
```

#### 关键参数:
- `--num_steps`: DiffusionPDE 200 步
- `--init_sigma`: 80 用于高噪声初始化
- `--zeta_pde`: 对 Helmholtz 来说 1e-4 是平衡的
- `--pde_ratio`: 0.8（最后 20% 步骤的引导）
- `--samples`: 1280 用于评估

#### 引导行为:
- 计算 $
abla_u 	ext{Residual}$ 同时考虑 $\Delta u$ 和 $k^2 u$ 项
- 引导样本朝向正确的振荡频率
- 特别有效于:
  - 确保正确的相位关系
  - 修正振荡幅度
  - 维持边界条件

#### 输出:
- `.mat` 文件: 生成的源-解对和残差
- `.png` 文件: 显示振荡模式的可视化

---

### 2.5 评估方法: CoCoGen

#### 命令:
```bash
python sample_eval.py \
    --pkl=./path/to/your/logs/helmholtz_edm/network-snapshot.pkl \
    --pde=helmholtz \
    --num_steps=200 \
    --init_sigma=80 \
    --zeta_pde=1e-4 \
    --pde_ratio=0.8 \
    --co_step=10 \
    --samples=1280 \
    --batch=64 \
    --save_mat=./path/to/your/res/helmholtz_cocogen.mat
```

#### 关键参数:
- 基本参数与 DiffusionPDE 相同
- `--co_step`: 10 个额外细化步骤

#### CoCoGen 对 Helmholtz 的优势:
- 迭代细化有助于修正相位误差
- 减少振荡区域的幅度不匹配
- 全局改善 Helmholtz PDE 的满足

#### 性能:
通常相比 DiffusionPDE 实现 10~20% 残差减少，对高频分量特别有益。

---

### 2.6 Phys-Instruct 推理

#### 使用训练好的少步模型:
```bash
python sample_eval.py \
    --pkl=./path/to/your/logs/helmholtz_phys_instruct/network-snapshot.pkl \
    --pde=helmholtz \
    --num_steps=4 \
    --init_sigma=1.5 \
    --samples=1280 \
    --batch=64 \
    --save_mat=./path/to/your/res/helmholtz_phys_instruct_4step.mat
```

#### 关键参数:
- `--num_steps`: 4（或训练目标）
- `--init_sigma`: 1.5（少步使用较低噪声）

#### 性能:
- **速度**: 4 步 vs EDM 200 步 = **50× 加速**
- **精度**: PDE 残差与 DiffusionPDE/CoCoGen 相当
- **振荡保持**: 成功维持振荡结构

---

## 3. 结果解读

生成的 `.mat` 文件包含:
- `all_gen`: 生成的样本 (N, 128, 128, 2)
  - 通道 0: 生成的源 $f$
  - 通道 1: 生成的解 $u$
- `pde_residual`: 对应的 PDE 残差

#### 物理检查:
- **振荡频率**: 应匹配 $k$（计算每单位长度的波数）
- **边界行为**: 检查是否满足边界条件
- **平滑性**: 解应该平滑（无棋盘格模式）
- **对称性**: 如果源具有对称性，解也应该有

---

## 4. Helmholtz 特定注意事项

### 4.1 波数选择
- **小 $k$**（$k < 1$）: 类似 Poisson 行为，更容易求解
- **中 $k$**（$k pprox 1$）: 平衡振荡，适合学习
- **大 $k$**（$k > 5$）: 高度振荡，需要精细网格和仔细训练

### 4.2 数值色散
- 有限差分方法可能引入数值色散
- **经验法则**: 每波长需要约 10 个网格点
- 对于 128×128 且 $k=1$: 波长 $\lambda = 2\pi/k pprox 6.28$ → 20 个网格点 ✓

### 4.3 共振和病态性
- 某些 $(k, \Omega)$ 组合导致共振（非唯一解）
- 确保数据生成使用稳定的参数范围
- 如果发生共振，添加小的阻尼项

### 4.4 吸收边界条件
- Dirichlet 的替代方案: Sommerfeld 辐射条件
- 对波问题更真实
- 需要修改数据生成和 PDE 残差计算

---

## 5. FAQ

**Q: 如何加速训练？**
- 使用更多 GPU（`--nproc_per_node=4`）
- 128×128 可能受益于混精度

**Q: 内存不足？**
- 将 `--batch-gpu` 减少到 16 或 24
- 使用梯度检查点

**Q: PDE 残差没有下降？**
- 验证 $k$ 值在数据和代码之间匹配
- 检查 `--pde_loss_scaling`（尝试 5e-4 或 2e-3）
- 确保归一化保持振荡结构

**Q: 生成的解缺乏振荡？**
- 增加训练时间
- 检查训练数据是否有足够的多样性
- 验证数据生成中 $k 
eq 0$

**Q: 解的频率错误？**
- **关键**: 验证 `HelmholtzResidual` 中的 $k$ 与数据生成匹配
- 检查归一化是否未扭曲波长
- 确保正确解释网格间距

**Q: 与 Poisson 的区别？**
- Helmholtz 有 $+k^2 u$ 项（波状 vs 扩散）
- 解是振荡的，不是单调的
- 需要更精细的空间分辨率以获得相同精度
