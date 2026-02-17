[中文版本](3_Navier_Stokes_instruct_CN.md) | [English](3_Navier_Stokes_instruct.md)

# Navier-Stokes Equation Experimental Guide

## 0. Quick Navigation

- **Beginner's Recommendation**: First read [0_ReadMeFirst.md](0_ReadMeFirst.md) to understand the basic concepts of the 5 methods.
- **Document Structure**: Data Generation → Training/Inference for Each Method → Result Comparison

---

## 1. Problem Background & Data Generation

### 1.1 Physical Equation
We focus on the 2D incompressible Navier-Stokes equations (vorticity-stream function formulation):

$$
\begin{align}
\partial_t \omega + u \cdot \nabla \omega &= \nu \Delta \omega + f \\
\nabla \cdot u &= 0
\end{align}
$$

Where:
- $\omega$ is vorticity
- $u$ is velocity field
- $\nu$ is viscosity coefficient
- $f$ is external forcing
- The incompressibility constraint $\nabla \cdot u = 0$ is automatically satisfied in vorticity formulation

### 1.2 Data Generation Steps

#### Step 1: Generate Raw Data Using Pseudo-Spectral Method
Code is located in `gen_data/non-bounded-ns/`.

```bash
cd gen_data/non-bounded-ns
python ns_2d.py
```

**Script Details**:
- **Method**: Pseudo-Spectral Method for high-accuracy time integration
- **Resolution**: 64×64 (default)
- **Time Evolution**: Solves from initial condition to steady state or periodic state
- **Output**: Vorticity field sequences

**Parameters to Modify** (in `ns_2d.py`):
```python
# Key parameters
N = 64          # Spatial resolution
T = 50          # Final time
dt = 0.001      # Time step
nu = 0.001      # Viscosity
n_samples = 10000  # Number of samples to generate
```

#### Step 2: Data Preprocessing
Generated data needs conversion to numpy format with proper slicing and normalization.

```python
# Example preprocessing script (preprocess_ns.py)
import numpy as np
import h5py
import os

# Load raw data (assuming .h5 format from ns_2d.py)
with h5py.File('./path/to/your/ns_raw_data.h5', 'r') as f:
    vorticity = f['vorticity'][:]  # (N_samples, 64, 64, T_steps)

# Select specific time snapshots or steady states
# For training, typically use final steady state or periodic snapshots
data_snapshots = vorticity[:, :, :, -1]  # Take final state (N_samples, 64, 64)

# Normalize to [-1, 1] range
vorticity_mean = data_snapshots.mean()
vorticity_std = data_snapshots.std()
data_norm = (data_snapshots - vorticity_mean) / (vorticity_std + 1e-8)
data_norm = np.clip(data_norm, -3, 3)  # Clip outliers
data_norm = (data_norm + 3) / 3 - 1    # Map to [-1, 1]

# Save as individual .npy files
os.makedirs('./path/to/your/data/NS-merged/', exist_ok=True)
for i in range(data_norm.shape[0]):
    # Add channel dimension: (64, 64) -> (64, 64, 1)
    sample = data_norm[i, :, :, np.newaxis].astype(np.float32)
    np.save(f'./path/to/your/data/NS-merged/ns_{i:05d}.npy', sample)

print(f"Saved {len(data_norm)} samples to ./path/to/your/data/NS-merged/")
```

**Output Check**:
```bash
ls -lh ./path/to/your/data/NS-merged/ | head -10
# Should see N_samples .npy files, each (64, 64, 1)
```

---

## 2. Method Training & Inference

### 2.1 EDM (Teacher Model) Training

#### Command:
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

#### Key Parameters:
- `--data`: Data directory (contains ns_*.npy files)
- `--batch`: Total batch size = 64 (2 GPUs × 32)
- `--duration`: Train for ~200M images (requires 15~30 hours for 64×64 resolution)
- `--ema`: EMA decay, 0.05 is standard
- `--snap`: Save checkpoint every 50 ticks (500K images)

#### Training Notes:
- NS is more complex than Darcy due to nonlinearity and turbulence
- Training may require longer duration or careful hyperparameter tuning
- Monitor loss curves for stability

#### Output:
- Final model: `./path/to/your/logs/ns_edm/network-snapshot.pkl`
- Intermediate checkpoints: `./path/to/your/logs/ns_edm/network-*.pkl`
---

### 2.2 PIDM (Physics-Informed Diffusion) Training

#### Command:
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

#### Key Parameters:
- `--pde`: Specify PDE type as `ns`
- `--pde-weight`: PDE Loss weight. **Important**: NS vorticity values are typically larger, so `1e-4` is appropriate. Avoid >1e-3.

#### PDE Implementation:
The `NSNonboundedResidual` class in `guidance/pde.py` computes:
$$
\text{residual} = \| \partial_t \omega + u \cdot \nabla \omega - \nu \Delta \omega \|^2
$$

However, since we're training on steady-state snapshots, $\partial_t \omega \approx 0$, so effectively:
$$
\text{residual} = \| u \cdot \nabla \omega - \nu \Delta \omega \|^2
$$

Velocity $u$ is recovered from vorticity $\omega$ via stream function $\psi$:
$$
\Delta \psi = \omega, \quad u = (-\partial_y \psi, \partial_x \psi)
$$

#### Training Monitoring:
- `pde_loss`: Should be smaller than Darcy due to implicit time-steady assumption
- `main_loss`: Diffusion loss, should decrease steadily
- Both should converge without oscillation

#### Output:
- `./path/to/your/logs/ns_pidm/network-snapshot.pkl`

---

### 2.3 Phys-Instruct Distillation Training ⭐

#### Prerequisites:
- EDM Teacher model (`./path/to/your/logs/ns_edm/network-snapshot.pkl`)
- Data preprocessing completed

#### Command:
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

#### Key Parameters:
- `--edm_model`: Key to teacher model path (`.pkl` file)
- `--pde_loss_scaling`: PDE Loss weight. **Note**: NS uses `1e-4` (lower than Darcy's `5e-3`) because vorticity magnitudes are larger
- `--duration`: Distillation typically requires 15~25M images for NS

#### Why Lower PDE Loss Scaling?
- NS vorticity fields have larger gradients and values
- PDE residual naturally has higher magnitude
- Lower scaling prevents PDE loss from dominating

#### Training Time:
About 6~10 hours (2× A100 GPUs)

#### Output:
- Final model: `./path/to/your/logs/ns_phys_instruct/network-snapshot.pkl`

---

### 2.4 Evaluation Method: DiffusionPDE

#### Prerequisites:
- EDM Teacher model

#### Command:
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

#### Key Parameters:
- `--num_steps`: 200 steps recommended for DiffusionPDE
- `--init_sigma`: 80 for high-noise initialization
- `--zeta_pde`: PDE gradient guidance weight (50 is balanced for NS)
- `--pde_ratio`: 0.8 means guidance starts at last 20% of steps
- `--samples`: 1280 for statistical evaluation

#### Guidance Behavior:
- DiffusionPDE computes $\nabla_{\omega} \text{Residual}$ at each step
- Guides samples toward physically consistent vorticity fields
- Particularly effective for reducing spurious vorticity structures

#### Output:
- `.mat` file: Generated vorticity fields and PDE residuals
- `.png` file: Visualization of vorticity patterns

---

### 2.5 Evaluation Method: CoCoGen

#### Command:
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

#### Key Parameters:
- Basic parameters same as DiffusionPDE
- `--co_step`: 10 additional refinement steps recommended

#### CoCoGen Advantage for NS:
- NS turbulent structures benefit from iterative refinement
- Additional steps help resolve fine-scale vorticity features
- Typically achieves 15~25% residual reduction vs DiffusionPDE

#### Performance:
Particularly effective for high Reynolds number flows with complex vorticity patterns.

---

### 2.6 Phys-Instruct Inference

#### Using Trained Few-step Model:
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

#### Key Parameters:
- `--num_steps`: 4 (or training target steps)
- `--init_sigma`: 1.5 (lower noise for few-step model)

#### Performance:
- **Speed**: 4 steps vs EDM 200 steps = **50× speedup**
- **Accuracy**: PDE residual comparable to or better than DiffusionPDE/CoCoGen
- **Quality**: Preserves turbulent structures and energy spectrum

---

## 3. Results

Generated `.mat` file contains:
- `all_gen`: Generated vorticity fields (N, 64, 64, 1)
- `pde_residual`: Corresponding PDE residuals
- Can visualize vorticity using colormap (e.g., `plt.imshow(omega, cmap='RdBu')`)

**Physical Checks:**
- Vorticity should show organized structures (vortices)
- No checkerboard patterns (indicates numerical instability)
- Symmetric/anti-symmetric patterns depending on forcing

---

## 4. NS-Specific Considerations

### 4.1 Reynolds Number Effects
- **Low Re** ($\nu$ large): Smooth vorticity, easier to learn
- **High Re** ($\nu$ small): Turbulent, requires more training data and longer duration

### 4.2 Pseudo-Spectral Method Details
The data generation uses spectral methods which provide:
- **Advantages**: High accuracy, exact treatment of derivatives
- **Limitations**: Periodic boundary conditions only
- **Aliasing**: Handled by 2/3 dealiasing rule in `ns_2d.py`

### 4.3 Time Integration
If generating time-series data:
- Use 4th-order Runge-Kutta for stability
- Ensure CFL condition: $\text{CFL} = \max(|u|) \frac{dt}{dx} < 0.5$

---

## 5. FAQ

**Q: How to speed up training?**
- Increase GPU count (`--nproc_per_node=4`)
- NS benefits more from multi-GPU due to 64×64 resolution

**Q: Out of memory for 64×64?**
- Reduce `--batch-gpu` to 16 or 24
- Use gradient accumulation: `--grad-accum=2`

**Q: PDE residual not decreasing?**
- Check `--pde_loss_scaling` (try 5e-4 or 2e-4)
- Verify vorticity normalization preserves gradients
- Ensure viscosity $\nu$ in code matches training data

**Q: Generated vorticity looks unrealistic?**
- Check if training data includes diverse flow patterns
- Increase training duration (`--duration=300` or more)
- Verify boundary conditions in data generation

**Q: Difference between NSResidual and NSNonboundedResidual?**
- `NSNonboundedResidual`: For periodic boundaries (spectral method)
- `NSResidual`: For bounded domains with walls (finite difference)

