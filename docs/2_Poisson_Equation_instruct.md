[中文版本](2_Poisson_Equation_instruct_CN.md) | [English](2_Poisson_Equation_instruct.md)

# Poisson Equation Experimental Guide

## 0. Quick Navigation

- **Beginner's Recommendation**: First read [0_ReadMeFirst.md](0_ReadMeFirst.md) to understand the basic concepts of the 5 methods.
- **Document Structure**: Data Generation → Training/Inference for Each Method → Result Comparison

---

## 1. Problem Background & Data Generation

### 1.1 Physical Equation
The Poisson equation is a classic elliptic partial differential equation:

$$
-\Delta u(x) = f(x), \quad x \in \Omega = [0,1]^2
$$

Where $f(x)$ is the source term. Boundary condition: Dirichlet boundary condition $u(x)=0$ on $\partial \Omega$.

### 1.2 Data Generation (MATLAB)

#### Step 1: Run MATLAB Generation Script
```bash
cd gen_data/static
matlab -batch "generate_poisson"
```

Script parameters (modify in `generate_poisson.m`):
- `N = 10000`: Number of samples
- `S = 32`: Resolution (32 recommended)
- GRF parameters: `alpha=2, tau=3`

Output: `.mat` file containing:
- `f_data`: Source term (N, S, S)
- `phi_data`: Solution (N, S, S)

#### Step 2: Convert to Python Format
Convert MATLAB-generated `.mat` data to numpy format with normalization.

```python
# Example script (convert_poisson.py)
import scipy.io as sio
import numpy as np
import os

mat = sio.loadmat('./path/to/your/poisson_data.mat')
f_data = mat['f_data']  # (N, S, S)
phi_data = mat['phi_data']

# Normalize to [-1, 1]
f_norm = (f_data - f_data.mean()) / (f_data.std() + 1e-6)
phi_norm = (phi_data - phi_data.mean()) / (phi_data.std() + 1e-6)

# Combine to (N, S, S, 2) format
combined = np.stack([f_norm, phi_norm], axis=-1).astype(np.float32)

# Save
os.makedirs('./path/to/your/data/Poisson-merged/', exist_ok=True)
for i in range(combined.shape[0]):
    np.save(f'./path/to/your/data/Poisson-merged/poisson_{i}.npy', combined[i])
```

**Output Check**:
```bash
ls -lh ./path/to/your/data/Poisson-merged/ | head -10
# Should see 10000 .npy files
```

---

## 2. Method Training & Inference

### 2.1 EDM (Teacher Model) Training

#### Command:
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

#### Key Parameters:
- `--data`: Data directory (contains poisson_*.npy files)
- `--batch`: Total batch size = 64 (2 GPUs × 32)
- `--duration`: Train for ~200M images (requires 12~24 hours, depends on GPU)
- `--ema`: EMA decay, 0.05 is standard
- `--snap`: Save checkpoint every 50 ticks (500K images)

#### Output:
- Final model: `./path/to/your/logs/poisson_edm/network-snapshot.pkl`
- Intermediate checkpoints: `./path/to/your/logs/poisson_edm/network-*.pkl`

---

### 2.2 PIDM (Physics-Informed Diffusion) Training

#### Command:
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

#### Key Parameters:
- `--pde`: Specify PDE type as `poisson`
- `--pde-weight`: PDE Loss weight. **Important**: Setting too large (>1e-3) causes training instability. Recommend `1e-4`.

#### PDE Implementation:
The `PoissonResidual` class in `guidance/pde.py` computes:
$$
\text{residual} = \| \Delta u + f \|^2
$$
using finite difference operators.

#### Training Monitoring:
Training logs will show `pde_loss` and `main_loss`. Both should decrease steadily.

#### Output:
- `./path/to/your/logs/poisson_pidm/network-snapshot.pkl`

---

### 2.3 Phys-Instruct Distillation Training ⭐

#### Prerequisites:
- EDM Teacher model (`./path/to/your/logs/poisson_edm/network-snapshot.pkl`)
- Data preprocessing completed

#### Command:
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

#### Key Parameters:
- `--edm_model`: Key to teacher model path (`.pkl` file)
- `--pde_loss_scaling`: PDE Loss weight, `1e-3` is recommended for Poisson
- `--duration`: Distillation typically requires only 10~20M images

#### Training Time:
About 4~8 hours (2× A100 GPUs)

#### Output:
- Final model: `./path/to/your/logs/poisson_phys_instruct/network-snapshot.pkl`

---

### 2.4 Evaluation Method: DiffusionPDE

#### Prerequisites:
- EDM Teacher model

#### Command:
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

#### Key Parameters:
- `--num_steps`: Sampling steps (200 recommended for DiffusionPDE)
- `--init_sigma`: Initial noise standard deviation, 80 for high-noise initialization
- `--zeta_pde`: PDE gradient guidance weight (0.01~0.1 range, 1 is balanced)
- `--pde_ratio`: When to start guidance (0.8 means last 20% of steps)
- `--samples`: Number of samples (1280 recommended for evaluation)

#### Output:
- `.mat` file: Generated samples and PDE residuals
- `.png` file: Visualization heatmaps

---

### 2.5 Evaluation Method: CoCoGen

#### Command:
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

#### Key Parameters:
- Basic parameters same as DiffusionPDE
- `--co_step`: Additional refinement steps (10 recommended)

#### Performance:
Typically reduces PDE residual by 10~20% compared to DiffusionPDE.

---

### 2.6 Phys-Instruct Inference

#### Using Trained Few-step Model:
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

#### Key Parameters:
- `--num_steps`: Set to 4 (or training target steps)
- `--init_sigma`: 1.5 (Phys-Instruct uses lower initial noise)

#### Performance:
- **Speed**: 4 steps vs EDM 200 steps = **50× speedup**
- **Accuracy**: PDE residual comparable to DiffusionPDE/CoCoGen

---

## 3. Results

Generated `.mat` file contains:
- `all_gen`: Generated samples (N, 32, 32, 2)
  - Channel 0: Generated source $f$
  - Channel 1: Generated solution $u$
- `pde_residual`: Corresponding PDE residual values

---

## 4. Poisson-Specific Considerations

### 4.1 Data Normalization
Unlike Darcy, Poisson typically has:
- Source $f$: Gaussian Random Field with varying amplitude
- Solution $u$: Depends on $f$ and boundary conditions

Ensure normalization preserves the relative scale between $f$ and $u$.

### 4.2 Boundary Condition Handling
The model learns implicit boundary conditions from training data. Ensure:
- All training samples satisfy $u=0$ on boundaries
- Network architecture preserves this constraint (or use post-processing)

---

## 5. FAQ

**Q: How to speed up training?**
- Increase GPU count (`--nproc_per_node=4`)
- Reduce batch size for better parallelism

**Q: Out of memory?**
- Reduce `--batch` and `--batch-gpu`
- Use gradient checkpointing

**Q: PDE residual not decreasing?**
- Check `--pde_loss_scaling` (try 1e-2 or 5e-3)
- Verify data normalization is correct

**Q: MATLAB script errors?**
- Ensure MATLAB version ≥ R2020a
- Check GRF generation library is installed

