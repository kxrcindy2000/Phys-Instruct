[English Version](1_Darcy_Flow_instruct.md) | [中文版本](1_Darcy_Flow_instruct_CN.md)

# Darcy Flow 实验指导

## 0. 快速导航

- **推荐阅读**: 首先阅读 [0_ReadMeFirst.md](0_ReadMeFirst.md) 了解 5 种方法的基本概念。
- **本文档结构**: 数据生成 → 各方法训练/推理 → 结果对比

---

## 1. 问题背景与数据生成

### 1.1 物理方程
我们考虑二维单位正方形上的静态 Darcy Flow 方程：

$$
-\nabla \cdot (a(x) \nabla u(x)) = f(x), \quad x \in (0,1)^2
$$

其中：
- $a(x)$ 是扩散系数（渗透率场），取值范围 [3, 12]（二值化）。
- $u(x)$ 是我们需要求解的解（流体压力）。
- $f(x) \equiv 1$ 是源项。
- 边界条件：Dirichlet 边界条件 $u(x)=0$ 在 $\partial \Omega$ 上。

### 1.2 数据生成步骤

#### 步骤 1: 生成原始数据
运行 Python 脚本生成系数场 $a(x)$ 并求解 $u(x)$。

```bash
cd gen_data/static
python gen_darcy.py --out_dir ./path/to/your/data/
# 默认生成 10000 个 32x32 的样本，分 7 个文件保存（共 70000 样本）
```

**命令行参数选项**:
- `--out_dir` (必需): HDF5 文件输出目录
- `--N`: 每个文件的样本数（默认: 10000）
- `--S`: 空间分辨率 SxS（默认: 32）
- `--reps`: 输出文件数（默认: 7）
- `--use_gaussian`: 使用高斯随机场（默认: False，使用 power-law）
- `--alpha`: Power-law 指数（默认: 3.5）
- `--tau`: Power-law 频率截断（默认: 0.4）
- `--ell`: 高斯相关长度（像素, 默认: 5.0）
- `--sigma`: 对数正态对比度缩放（默认: 0.5）
- `--base_seed`: 随机种子用于可重复性（默认: 12345）
- `--compress/--no_compress`: 启用/禁用 gzip 压缩（默认: 启用）
- `--solver`: 选择 'spsolve' 或 'cg'（默认: spsolve）

**自定义参数示例**:
```bash
python gen_darcy.py --out_dir ./path/to/your/dataset/darcy/ --N 10000 --S 32 --reps 7 --use_gaussian --ell 3.5 --sigma 0.5
```

**参数修改**（如需生成不同规模数据）:
- 使用命令行参数（见上方示例）自定义生成选项
- `N`: 每批样本数
- `S`: 分辨率（32 推荐）
- `reps`: 输出文件数（默认 7 个文件，共 70000 样本）

#### 步骤 2: 数据预处理与合并
将多个 `.h5` 文件合并并归一化。

```bash
cd ../../  # 返回根目录
python merge_data.py
```

**检查 merge_data.py 中的路径**:
- 输入: `./path/to/your/lowresdata/10000-32-32_{j}.h5`（5 个文件，包含 $a$ 和 $u$）
- 输出: `./path/to/your/data/Darcy-merged/merge_{i}.npy`（50000 个样本）
- 数据格式: (32, 32, 2)，其中通道 0 = $a$，通道 1 = $u$
- 归一化: $a_{\text{norm}} = a \times 0.2 - 1.5$，$u_{\text{norm}} = u \times 75 - 0.9$（范围 [-1, 1]）

**输出检查**:
```bash
ls -lh ./path/to/your/data/Darcy-merged/ | head -10
# 应该看到 50000 个 .npy 文件
```

---

## 2. 方法训练与推理

### 2.1 EDM (Teacher Model) 训练

#### 命令:
考虑多卡运行（默认为双卡，可以通过调整 --nproc_per_node 进行设置），请运行：
```bash
torchrun --standalone --nproc_per_node=2 edm_train.py \
    --outdir=./path/to/your/logs/darcy_edm \
    --data=./path/to/your/data/Darcy-merged/ \
    --arch=ddpmpp \
    --batch=64 \
    --batch-gpu=32 \
    --duration=200 \
    --ema=0.05 \
    --tick=10 \
    --snap=50
```
或者考虑单卡，请运行：

```bash
python3 edm_train.py \
    --outdir=./path/to/your/logs/darcy_edm \
    --data=./path/to/your/data/Darcy-merged/ \
    --arch=ddpmpp \
    --batch=64 \
    --batch-gpu=32 \
    --duration=200 \
    --ema=0.05 \
    --tick=10 \
    --snap=50
```
#### 关键参数:
- `--data`: 数据目录（包含 merge_*.npy 文件）
- `--batch`: 总 batch size = 64（2 卡 × 32）
- `--ema`: EMA 衰减，0.05 是标准值
- `--snap`: 每 50 个 ticks（500K 图片）保存一次 checkpoint

#### 输出:
- 最终模型: `./path/to/your/logs/darcy_edm/network-snapshot.pkl`
- 中间 checkpoints: `./path/to/your/logs/darcy_edm/network-*.pkl`

#### 预训练模型:
我们提供了预训练模型权重。可从 [Google Drive](https://drive.google.com/drive/folders/17wCFP9c0uybhqYIeDsA9bblaycSQ_Ro2?usp=drive_link) 下载 `darcy_edm.pkl`。

---

### 2.2 PIDM (Physics-Informed Diffusion) 训练

#### 命令:
```bash
torchrun --standalone --nproc_per_node=2 pidm_train.py \
    --outdir=./path/to/your/logs/darcy_pidm \
    --data=./path/to/your/data/Darcy-merged/ \
    --pde=darcy \
    --pde-weight=1e-4 \
    --arch=ddpmpp \
    --batch=64 \
    --batch-gpu=32 \
    --duration=200 \
    --ema=0.05
```

#### 关键参数:
- `--pde`: 指定 PDE 类型为 `darcy`
- `--pde-weight`: PDE Loss 的权重。**重要**: 设置过大（>1e-3）会导致训练不稳定。推荐从 `1e-4` 开始。

#### 监控训练:
训练日志会显示 `pde_loss` 和 `main_loss`。理想情况下二者应该平衡增长。

#### 输出:
- `./path/to/your/logs/darcy_pidm/network-snapshot.pkl`

---

### 2.3 Phys-Instruct 蒸馏训练 ⭐

#### 前置要求:
- EDM Teacher 模型（`./path/to/your/logs/darcy_edm/network-snapshot.pkl` 或下载的 `darcy_edm.pkl`）
- 数据预处理完成

#### 命令:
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
    --batch-gpu=16 \
    --duration=20 \
    --num_step=4 \
    --tick=5 \
    --snap=10
```

#### 关键参数:
- `--edm_model`: Teacher 模型路径的key（必须）
- `--pde_loss_scaling`: PDE Loss 权重，`5e-3` 是 Darcy 的推荐值
- `--num_step`: Teacher EDM 在计算分布匹配时使用的步数，通常 1-4
- `--duration`: 蒸馏通常只需 10~20M 图片

#### 训练时长:
约 4~8 小时（2 卡 A100）

#### 输出:
- 最终模型: `./path/to/your/logs/darcy_phys_instruct/network-snapshot.pkl` (可用于 1~4 步推理)

---

## 2.0 快速开始（使用预训练模型）

如果您不想从头训练，可以从 [Google Drive](https://drive.google.com/drive/folders/17wCFP9c0uybhqYIeDsA9bblaycSQ_Ro2?usp=drive_link) 下载预训练模型，直接运行评估。

### 步骤 1：下载预训练模型

如果还没安装 gdown：
```bash
pip install gdown
```

下载所有模型：
```bash
mkdir -p ./path/to/your/logs/pretrained
cd ./path/to/your/logs/pretrained
gdown --folder https://drive.google.com/drive/folders/17wCFP9c0uybhqYIeDsA9bblaycSQ_Ro2
```

### 步骤 2：验证下载

检查文件是否完整：
```bash
ls -lh ./path/to/your/logs/pretrained/
# 应该看到：
# darcy_teacher.pkl (213 MB)
# darcy_pidm.pkl (213 MB)
# darcy_distilled_4step.pkl (426 MB)
# darcy_forward.pkl (299 MB)
```

### 步骤 3：运行评估

现在您可以参考下面的 2.4-2.7 部分，使用预训练模型代替自训练的模型。替换模型路径：
- `./path/to/your/logs/darcy_edm/network-snapshot.pkl` → `./path/to/your/logs/pretrained/darcy_teacher.pkl`
- `./path/to/your/logs/darcy_phys_instruct/network-snapshot.pkl` → `./path/to/your/logs/pretrained/darcy_distilled_4step.pkl`

---

### 2.4 评估方法：DiffusionPDE

#### 前置要求:
- EDM Teacher 模型(`./path/to/your/logs/darcy_edm/network-snapshot.pkl` 或下载的 `darcy_teacher.pkl`)

#### 方法 A: 使用配置脚本（推荐）✨

最简洁的方式 - 脚本自动查找最新训练的模型：

```bash
python ./scripts/run_sample_eval.py --config ./configs/sample_eval_diffusionpde.yaml
```

此命令使用 `configs/sample_eval_diffusionpde.yaml` 配置文件，其中包含：
- 模型路径模式：`./path/to/your/logs/darcy*`（自动查找最新模型）
- 所有必需的评估参数
- 输出目录设置

#### 方法 B: 直接调用脚本（自训练模型）

如果您训练了自己的 EDM 模型，需要更多控制：
```bash
python sample_eval.py \
    --pkl=./path/to/your/logs/darcy_edm/network-snapshot.pkl \
    --pde=darcy \
    --num_steps=200 \
    --init_sigma=80 \
    --zeta_pde=0.03 \
    --pde_ratio=0.8 \
    --samples=1280 \
    --batch=64 \
    --save_mat=./path/to/your/darcy_diffusionpde.mat \
    --save_panel=./path/to/your/darcy_diffusionpde.png
```

#### 方法 C: 直接调用脚本（预训练模型）

如果您下载了预训练的 `darcy_teacher.pkl`：
```bash
python sample_eval.py \
    --pkl=./path/to/your/logs/pretrained/darcy_teacher.pkl \
    --pde=darcy \
    --num_steps=200 \
    --init_sigma=80 \
    --zeta_pde=0.03 \
    --pde_ratio=0.8 \
    --samples=1280 \
    --batch=64 \
    --save_mat=./path/to/your/darcy_diffusionpde.mat \
    --save_panel=./path/to/your/darcy_diffusionpde.png
```

#### 关键参数:
- `--num_steps`: 采样步数（200 推荐用于 DiffusionPDE）
- `--init_sigma`: 初始噪声标准差，80 对应 EDM 的高噪声初始化
- `--zeta_pde`: PDE 梯度引导权重（0.01~0.1 范围，0.03 是平衡值）
- `--pde_ratio`: 何时开始引导（0.8 表示最后 20% 的步数引入 PDE）
- `--samples`: 生成样本数（1280 推荐用于统计评估）

#### 输出:
- `.mat` 文件: 生成的样本和计算的 PDE 残差
- `.png` 文件: 可视化结果（前几个样本的热力图）

---

### 2.5 评估方法：CoCoGen

#### 方法 A: 使用配置脚本（推荐）✨

```bash
python ./scripts/run_sample_eval.py --config ./configs/sample_eval_cocogen.yaml
```

#### 方法 B: 直接调用脚本（自训练模型）

```bash
python sample_eval.py \
    --pkl=./path/to/your/logs/darcy_edm/network-snapshot.pkl \
    --pde=darcy \
    --num_steps=200 \
    --init_sigma=80 \
    --zeta_pde=0.03 \
    --pde_ratio=0.8 \
    --co_step=10 \
    --samples=1280 \
    --batch=64 \
    --save_mat=./path/to/your/darcy_cocogen.mat
```

#### 方法 C: 直接调用脚本（预训练模型）

如果您下载了预训练的 `darcy_teacher.pkl`：
```bash
python sample_eval.py \
    --pkl=./path/to/your/logs/pretrained/darcy_teacher.pkl \
    --pde=darcy \
    --num_steps=200 \
    --init_sigma=80 \
    --zeta_pde=0.03 \
    --pde_ratio=0.8 \
    --co_step=10 \
    --samples=1280 \
    --batch=64 \
    --save_mat=./path/to/your/darcy_cocogen.mat
```

#### 关键参数:
- 基本参数同 DiffusionPDE
- `--co_step`: 额外细化步数（10 步推荐）

#### 性能:
通常比 DiffusionPDE 降低 10~20% 的 PDE 残差，代价是额外 10 步采样。

---

### 2.6 Phys-Instruct 推理

#### 方法 A: 使用配置脚本（推荐）✨

```bash
python ./scripts/run_sample_eval.py --config ./configs/sample_eval_4step.yaml
```

#### 方法 B: 直接调用脚本（自训练模型）

使用您训练好的 Few-step 模型:
```bash
python sample_eval.py \
    --pkl=./path/to/your/logs/darcy_phys_instruct/network-snapshot.pkl \
    --pde=darcy \
    --num_steps=4 \
    --init_sigma=1.5 \
    --samples=1280 \
    --batch=64 \
    --save_mat=./path/to/your/darcy_phys_instruct_4step.mat
```

#### 方法 C: 直接调用脚本（预训练模型）

如果您下载了预训练的 `darcy_distilled_4step.pkl`：
```bash
python sample_eval.py \
    --pkl=./path/to/your/logs/pretrained/darcy_distilled_4step.pkl \
    --pde=darcy \
    --num_steps=4 \
    --init_sigma=1.5 \
    --sigma_min=0.02 \
    --samples=1280 \
    --batch=64 \
    --save_mat=./path/to/your/darcy_phys_instruct_4step.mat
```

#### 关键参数:
- `--num_steps`: 设置为 4（或训练时的目标步数）
- `--init_sigma`: 1.5（Phys-Instruct 使用较低的初始噪声）
- 其余参数同上

#### 性能:
- **速度**: 4 步 vs EDM 200 步 = **50 倍加速**
- **精度**: PDE 残差与 DiffusionPDE/CoCoGen 相当或更优

---

### 2.7 评估：Darcy Forward 模型（可选）

评估模型在给定系数场条件下求解 Darcy 流的能力：

#### 使用自训练模型:

```bash
python ./eval_darcy_forward.py \
    --network ./path/to/your/logs/darcy* \
    --datapath ./path/to/your/test_data.h5 \
    --init_sigma 1.5 \
    --pde darcy \
    --save_plots
```

#### 使用预训练模型:

```bash
python ./eval_darcy_forward.py \
    --network ./path/to/your/logs/pretrained/darcy_teacher.pkl \
    --datapath ./path/to/your/test_data.h5 \
    --init_sigma 1.5 \
    --pde darcy \
    --save_plots
```

#### 密钥参数：
- `--network`: 模型路径模式（支持通配符如 `./path/to/your/logs/darcy*` 以自动查找最新模型）
- `--datapath`: HDF5 测试数据路径
- `--init_sigma`: 噪声水平（正向评估建议 1.5）
- `--save_plots`: 保存可视化图表到 `./path/to/your/res/`

#### 输出：
- 物理空间中的相对 L2 误差
- PDE 残差指标
- 可视化图表（如果启用了 `--save_plots`）

---

## 3. 结果解读

生成的 `.mat` 文件包含:
- `all_gen`: 生成的样本 (N, 32, 32, 2)
  - 通道 0: 生成的系数 $a$
  - 通道 1: 生成的解 $u$
- `pde_residual`: 对应的 PDE 残差值

---

## 4. 下游任务 (可选)

### 4.1 ControlNet: 给定系数预测解

```bash
python ./scripts/run_control_train.py --config ./configs/control_train_2gpu.yaml
```

该方法冻结 Phys-Instruct 1步 backbone，仅训练额外的 ControlNet 分支，学习从 $a$ 条件预测 $u$。

---

## 5. 常见问题

**Q: 如何加速训练？**
- 增加 GPU 卡数（`--nproc_per_node=4`）
- 减小 batch size（`--batch=32`）允许更多 data parallel 的 GPU 参与

**Q: 显存不足？**
- 减小 `--batch` 和 `--batch-gpu`
- 启用梯度累积（见脚本中的 `--grad-accum`）

**Q: PDE 残差没有下降？**
- 检查 `--pde_loss_scaling` 是否过小（试试 1e-2）
- 确保数据归一化正确（见 1.2 步骤 2）

**Q: 可以用不同的 Teacher 吗？**
- 可以。`--edm_model` 接受任何 `.pkl` 文件。建议用同一数据集上训练的 EDM。
