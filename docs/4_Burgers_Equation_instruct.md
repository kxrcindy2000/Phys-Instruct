[中文版本](4_Burgers_Equation_instruct_CN.md) | [English](4_Burgers_Equation_instruct.md)

# Burgers Equation Experimental Guide

## 0. Quick Navigation

- **Beginner's Recommendation**: First read [0_ReadMeFirst.md](0_ReadMeFirst.md) to understand the basic concepts of the 5 methods.
- **Document Structure**: Data Generation → Training/Inference for Each Method → Result Comparison

---

## 1. Problem Background & Data Generation

### 1.1 Physical Equation
The 1D Burgers equation is a nonlinear PDE combining convection and diffusion:

$$
\partial_t u + u \partial_x u = \nu \partial_{xx} u
$$

Where:
- $u(x,t)$ is the solution (velocity field)
- $\nu$ is viscosity coefficient
- The nonlinear term $u \partial_x u$ represents convection
- The linear term $\nu \partial_{xx} u$ represents diffusion

### 1.2 Space-Time Formulation
Although Burgers is a 1D PDE, we train the diffusion model on **space-time plots** as 2D images:
- **X-axis**: Spatial coordinate $x \in [0, 1]$
- **Y-axis**: Time coordinate $t \in [0, T]$
- **Pixel value**: Solution $u(x,t)$

This formulation allows the model to learn entire solution trajectories simultaneously.

### 1.3 Data Generation Steps

#### Step 1: Generate Raw Data Using MATLAB
```bash
cd gen_data/burgers
matlab -batch "gen_burgers1"
```

**MATLAB Script Details** (`gen_burgers1.m`):
- **Method**: Spectral method or finite difference method
- **Spatial Resolution**: 128 points (default)
- **Temporal Resolution**: 128 time steps (default)
- **Viscosity**: $\nu = 0.01$ (default, adjustable)
- **Initial Condition**: Random Gaussian or sinusoidal perturbations
- **Output**: `.mat` file containing space-time data

**Parameters to Modify**:
```matlab
% In gen_burgers1.m
N_spatial = 128;   % Spatial resolution
N_temporal = 128;  % Temporal resolution
nu = 0.01;         % Viscosity
N_samples = 10000; % Number of samples
T_final = 1.0;     % Final time
```

#### Step 2: Data Preprocessing and Format Conversion
Convert MATLAB data to numpy format for PyTorch training.

```python
# Example preprocessing script (preprocess_burgers.py)
import scipy.io as sio
import numpy as np
import os

# Load MATLAB data
mat = sio.loadmat('./path/to/your/burgers_raw_data.mat')
u_data = mat['u_data']  # (N_samples, N_spatial, N_temporal)

# Ensure correct shape: (N, 128, 128)
print(f"Original shape: {u_data.shape}")

# Normalize to [-1, 1] range
# Burgers solutions typically in range [-1, 2]
u_min = u_data.min()
u_max = u_data.max()
u_norm = 2 * (u_data - u_min) / (u_max - u_min + 1e-8) - 1

# Alternative: Z-score normalization
# u_mean = u_data.mean()
# u_std = u_data.std()
# u_norm = (u_data - u_mean) / (u_std + 1e-8)
# u_norm = np.clip(u_norm, -3, 3) / 3  # Clip and map to [-1, 1]

# Add channel dimension: (N, 128, 128) -> (N, 128, 128, 1)
u_norm = u_norm[:, :, :, np.newaxis].astype(np.float32)

# Save as individual .npy files
os.makedirs('./path/to/your/data/Burgers-merged/', exist_ok=True)
for i in range(u_norm.shape[0]):
    np.save(f'./path/to/your/data/Burgers-merged/burgers_{i:05d}.npy', u_norm[i])

print(f"Saved {len(u_norm)} samples to ./path/to/your/data/Burgers-merged/")
print(f"Data range: [{u_norm.min():.3f}, {u_norm.max():.3f}]")
```

**Output Check**:
```bash
ls -lh data/Burgers-merged/ | head -10
# Should see N_samples .npy files, each (128, 128, 1)
```

---

## 2. Method Training & Inference

### 2.1 EDM (Teacher Model) Training

#### Command:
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

#### Key Parameters:
- `--data`: Data directory (contains burgers_*.npy files)
- `--batch`: Total batch size = 64 (2 GPUs × 32)
- `--duration`: Train for ~200M images (20~40 hours for 128×128 resolution)
- `--ema`: EMA decay, 0.05 standard
- `--snap`: Save checkpoint every 50 ticks

#### Training Notes:
- 128×128 resolution requires more memory than 32×32 (Darcy) or 64×64 (NS)
- May need to reduce `--batch-gpu` if memory is limited
- Training time is longer due to larger spatial dimension

#### Output:
- Final model: `./path/to/your/logs/burgers_edm/network-snapshot.pkl`
- Intermediate checkpoints: `./path/to/your/logs/burgers_edm/network-*.pkl`

---

### 2.2 PIDM (Physics-Informed Diffusion) Training

#### Command:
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

#### Key Parameters:
- `--pde`: Specify PDE type as `burgers`
- `--pde-weight`: PDE Loss weight. `1e-4` is recommended. Burgers nonlinearity makes higher weights unstable.

#### PDE Implementation:
The `BurgersResidual` class in `guidance/pde.py` computes:
$$
\text{residual} = \| \partial_t u + u \partial_x u - \nu \partial_{xx} u \|^2
$$

Implementation uses finite differences on the space-time grid:
- **Time derivative**: $\partial_t u \approx \frac{u_{i,j+1} - u_{i,j-1}}{2\Delta t}$
- **Spatial derivatives**: Central differences in $x$ direction
- **Boundary handling**: Periodic or zero-gradient

#### Training Monitoring:
- `pde_loss`: Should decrease steadily after initial warm-up
- Watch for oscillations indicating instability (reduce `--pde-weight`)
- Nonlinear term $u \partial_x u$ can cause gradient spikes

#### Output:
- `./path/to/your/logs/burgers_pidm/network-snapshot.pkl`

---

### 2.3 Phys-Instruct Distillation Training ⭐

#### Prerequisites:
- EDM Teacher model (`./path/to/your/logs/burgers_edm/network-snapshot.pkl`)
- Data preprocessing completed

#### Command:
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

#### Key Parameters:
- `--edm_model`: Key to teacher model path (`.pkl` file)
- `--pde_loss_scaling`: PDE Loss weight, `1e-3` recommended for Burgers (intermediate value between Darcy and NS)
- `--duration`: 15~25M images typical for Burgers

#### Why 1e-3 for Burgers?
- Burgers has moderate solution magnitudes (between Darcy and NS)
- Nonlinearity requires careful balancing of PDE loss
- Too high: Training instability from nonlinear term
- Too low: Insufficient physics guidance

#### Training Time:
About 8~12 hours (2× A100 GPUs)

#### Output:
- Final model: `./path/to/your/logs/burgers_phys_instruct/network-snapshot.pkl`

---

### 2.4 Evaluation Method: DiffusionPDE

#### Prerequisites:
- EDM Teacher model

#### Command:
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

#### Key Parameters:
- `--num_steps`: 200 steps for DiffusionPDE
- `--init_sigma`: 80 for high-noise initialization
- `--zeta_pde`: 0.01 is balanced for Burgers
- `--pde_ratio`: 0.8 (guidance in last 20% of steps)
- `--samples`: 1280 for evaluation

#### Guidance Behavior:
- Computes $\nabla_u \text{Residual}$ at each sampling step
- Guides space-time plots toward physically consistent solutions
- Particularly effective for ensuring:
  - Shock formation at correct locations
  - Smooth decay regions match viscous dissipation
  - Time evolution consistency

#### Output:
- `.mat` file: Generated space-time solutions and residuals
- `.png` file: Visualization of $u(x,t)$ heatmaps

---

### 2.5 Evaluation Method: CoCoGen

#### Command:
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

#### Key Parameters:
- Basic parameters same as DiffusionPDE
- `--co_step`: 10 additional refinement steps

#### CoCoGen Advantage for Burgers:
- Iterative refinement helps sharpen shock fronts
- Reduces numerical diffusion artifacts
- Improves satisfaction of boundary conditions

#### Performance:
Typically 12~18% residual reduction compared to DiffusionPDE.

---

### 2.6 Phys-Instruct Inference

#### Using Trained Few-step Model:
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

#### Key Parameters:
- `--num_steps`: 4 (or training target)
- `--init_sigma`: 1.5 (lower noise for few-step)

#### Performance:
- **Speed**: 4 steps vs EDM 200 steps = **50× speedup**
- **Accuracy**: PDE residual comparable to DiffusionPDE/CoCoGen
- **Shock Preservation**: Successfully captures shock dynamics

---

## 3. Results

Generated `.mat` file contains:
- `all_gen`: Generated space-time solutions (N, 128, 128, 1)
- `pde_residual`: Corresponding PDE residuals

**Physical Checks:**
- **Shock Formation**: Steep gradients should form and propagate correctly
- **Smoothness**: Away from shocks, solution should be smooth
- **Time Consistency**: No temporal discontinuities or oscillations

**Visualization Tips:**
```python
import matplotlib.pyplot as plt
import numpy as np

# Load generated data
data = scipy.io.loadmat('./path/to/your/burgers_phys_instruct_4step.mat')
u_gen = data['all_gen'][0, :, :, 0]  # First sample

# Plot space-time diagram
plt.figure(figsize=(10, 6))
plt.imshow(u_gen.T, aspect='auto', origin='lower', cmap='RdBu_r',
           extent=[0, 1, 0, 1])
plt.colorbar(label='u(x,t)')
plt.xlabel('Space (x)')
plt.ylabel('Time (t)')
plt.title('Burgers Solution: Space-Time Plot')
plt.show()

# Plot time slices
fig, axes = plt.subplots(1, 4, figsize=(16, 4))
times = [0, 42, 85, 127]  # Different time steps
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

## 4. Burgers-Specific Considerations

### 4.1 Shock Formation and Propagation
- **Inviscid Burgers** ($\nu = 0$): Shocks form discontinuously
- **Viscous Burgers** ($\nu > 0$): Shocks have finite width $\sim \sqrt{\nu t}$
- Model must learn correct shock speed: $v_{shock} = \frac{u_L + u_R}{2}$

### 4.2 Cole-Hopf Transformation
Burgers equation can be linearized via Cole-Hopf transformation:
$$
u = -2\nu \frac{\partial_x \phi}{\phi}, \quad \partial_t \phi = \nu \partial_{xx} \phi
$$

This transforms Burgers to heat equation. However, we train directly on $u$ for generality.

### 4.3 Numerical Considerations
- **Spatial discretization**: Centered differences generally sufficient
- **Shock capturing**: Model implicitly learns shock structure from data
- **CFL condition**: Ensure data generation used stable time stepping

### 4.4 Space-Time vs Sequential Prediction
- **Our approach**: Treat entire $(x,t)$ evolution as single 2D image
- **Alternative**: Auto-regressive prediction $u(t+\Delta t)$ from $u(t)$
- Space-time formulation is more stable and faster

---

## 5. FAQ

**Q: How to speed up training?**
- Use more GPUs (`--nproc_per_node=4`) - essential for 128×128
- Mixed precision training (if supported)

**Q: Out of memory?**
- Reduce `--batch-gpu` to 16 or 24
- Reduce `--batch` to 32
- Use gradient accumulation

**Q: PDE residual not decreasing?**
- Check `--pde_loss_scaling` (try 5e-4 or 2e-3)
- Verify normalization preserves solution range
- Ensure $\nu$ in residual computation matches data generation

**Q: Generated shocks are too smooth?**
- Increase PDE loss weight slightly
- Check if training data has sufficient shock examples
- Verify data generation used appropriate $\nu$ (not too large)

**Q: Time evolution looks unrealistic?**
- Ensure temporal discretization in data generation was stable
- Check boundary conditions (periodic vs Dirichlet)
- Verify no data corruption during preprocessing

**Q: Difference from 2D problems?**
- Burgers is 1D but visualized as 2D space-time
- Y-axis is time, not second spatial dimension
- Residual computation includes time derivative

