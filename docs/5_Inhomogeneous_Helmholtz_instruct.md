[中文版本](5_Inhomogeneous_Helmholtz_instruct_CN.md) | [English](5_Inhomogeneous_Helmholtz_instruct.md)

# Inhomogeneous Helmholtz Equation Experimental Guide

## 0. Quick Navigation

- **Beginner's Recommendation**: First read [0_ReadMeFirst.md](0_ReadMeFirst.md) to understand the basic concepts of the 5 methods.
- **Document Structure**: Data Generation → Training/Inference for Each Method → Result Comparison

---

## 1. Problem Background & Data Generation

### 1.1 Physical Equation
The inhomogeneous Helmholtz equation appears in acoustics, electromagnetics, and wave propagation:

$$
(\Delta + k^2) u(x) = f(x), \quad x \in \Omega = [0,1]^2
$$

Where:
- $u(x)$ is the solution (e.g., acoustic pressure, electric field)
- $k$ is the wave number (related to frequency: $k = 2\pi/\lambda$)
- $f(x)$ is the source term
- Boundary condition: Typically Dirichlet $u=0$ or absorbing boundary conditions

### 1.2 Wave Number Significance
- **$k$ small**: Long wavelength, smooth solutions (close to Poisson)
- **$k$ large**: Short wavelength, highly oscillatory solutions (challenging)
- **$k^2 < 0$**: Modified Helmholtz (exponential decay, no oscillations)
- **$k^2 > 0$**: Standard Helmholtz (oscillatory solutions)

Default: $k = 1$ in our experiments.

### 1.3 Data Generation Steps

#### Step 1: Generate Raw Data Using MATLAB
```bash
cd gen_data/static
matlab -batch "generate_inhom_helmholtz"
```

**MATLAB Script Details** (`generate_inhom_helmholtz.m`):
- **Method**: Finite difference or finite element method
- **Resolution**: 128×128 (default)
- **Wave Number**: $k = 1$ (adjustable)
- **Source Term**: Random Gaussian or point sources
- **Solver**: Direct solver (backslash) or iterative (GMRES)
- **Output**: `.mat` file with $f$ and $u$

**Parameters to Modify**:
```matlab
% In generate_inhom_helmholtz.m
N = 128;           % Spatial resolution
k = 1;             % Wave number
N_samples = 10000; % Number of samples
source_type = 'gaussian';  % 'gaussian', 'point', or 'random'
```

#### Step 2: Data Preprocessing and Format Conversion
Convert MATLAB data to numpy format with proper normalization.

```python
# Example preprocessing script (preprocess_helmholtz.py)
import scipy.io as sio
import numpy as np
import os

# Load MATLAB data
mat = sio.loadmat('./path/to/your/helmholtz_raw_data.mat')
f_data = mat['f_data']  # Source: (N_samples, 128, 128)
u_data = mat['u_data']  # Solution: (N_samples, 128, 128)

print(f"Source range: [{f_data.min():.3e}, {f_data.max():.3e}]")
print(f"Solution range: [{u_data.min():.3e}, {u_data.max():.3e}]")

# Normalize each field independently to [-1, 1]
# Important: Helmholtz solutions can be oscillatory with both positive/negative values

# Method 1: Min-max normalization
f_min, f_max = f_data.min(), f_data.max()
u_min, u_max = u_data.min(), u_data.max()

f_norm = 2 * (f_data - f_min) / (f_max - f_min + 1e-8) - 1
u_norm = 2 * (u_data - u_min) / (u_max - u_min + 1e-8) - 1

# Method 2: Z-score normalization (alternative)
# f_norm = (f_data - f_data.mean()) / (f_data.std() + 1e-8)
# u_norm = (u_data - u_data.mean()) / (u_data.std() + 1e-8)
# f_norm = np.clip(f_norm, -3, 3) / 3
# u_norm = np.clip(u_norm, -3, 3) / 3

# Combine: (N, 128, 128, 2) where channel 0=f, channel 1=u
combined = np.stack([f_norm, u_norm], axis=-1).astype(np.float32)

# Save as individual .npy files
os.makedirs('./path/to/your/data/Helmholtz-merged/', exist_ok=True)
for i in range(combined.shape[0]):
    np.save(f'./path/to/your/data/Helmholtz-merged/helmholtz_{i:05d}.npy', combined[i])

print(f"Saved {len(combined)} samples to ./path/to/your/data/Helmholtz-merged/")
print(f"Normalized f range: [{f_norm.min():.3f}, {f_norm.max():.3f}]")
print(f"Normalized u range: [{u_norm.min():.3f}, {u_norm.max():.3f}]")
```

**Important Normalization Note**:
- Helmholtz solutions have oscillatory nature (positive and negative values)
- Ensure normalization preserves zero-crossings and phase information
- Avoid clipping that might remove important oscillatory structure

**Output Check**:
```bash
ls -lh data/Helmholtz-merged/ | head -10
# Should see N_samples .npy files, each (128, 128, 2)
```

---

## 2. Method Training & Inference

### 2.1 EDM (Teacher Model) Training

#### Command:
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

#### Key Parameters:
- `--data`: Data directory (contains helmholtz_*.npy files)
- `--batch`: Total batch size = 64 (2 GPUs × 32)
- `--duration`: Train for ~200M images (20~40 hours for 128×128 resolution)
- `--ema`: EMA decay, 0.05 standard
- `--snap`: Save checkpoint every 50 ticks

#### Training Notes:
- Helmholtz with oscillatory solutions is challenging for generative models
- May require longer training than Poisson or Darcy
- Watch for mode collapse (all solutions looking similar)
- Oscillatory patterns require careful network capacity

#### Output:
- Final model: `./path/to/your/logs/helmholtz_edm/network-snapshot.pkl`
- Intermediate checkpoints: `./path/to/your/logs/helmholtz_edm/network-*.pkl`

---

### 2.2 PIDM (Physics-Informed Diffusion) Training

#### Command:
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

#### Key Parameters:
- `--pde`: Specify PDE type as `helmholtz`
- `--pde-weight`: PDE Loss weight. `1e-4` recommended. Higher values can be unstable due to oscillatory solutions.

#### PDE Implementation:
The `HelmholtzResidual` class in `guidance/pde.py` computes:
$$
\text{residual} = \| \Delta u + k^2 u - f \|^2
$$

Implementation details:
- **Laplacian**: Computed via finite differences (5-point stencil)
- **Wave number**: Must match data generation (default $k=1$)
- **Oscillatory handling**: Residual naturally handles positive/negative values

#### Training Monitoring:
- `pde_loss`: May fluctuate more than Poisson due to oscillations
- Ensure $k$ value in code matches data generation
- Monitor generated samples for correct oscillation frequency

#### Output:
- `./path/to/your/logs/helmholtz_pidm/network-snapshot.pkl`

---

### 2.3 Phys-Instruct Distillation Training ⭐

#### Prerequisites:
- EDM Teacher model (`./path/to/your/logs/helmholtz_edm/network-snapshot.pkl`)
- Data preprocessing completed
- **Critical**: Ensure $k$ value consistency between data generation and training

#### Command:
```bash
torchrun --standalone --nproc_per_node=2 fix_t_train.py \
    --outdir=./path/to/your/logs/helmholtz_phys_instruct \
    --data=./path/to/your/data/Helmholtz-merged/ \
    --pde=helmholtz \
    --pde_loss_scaling=1e-3 \
    --init_sigma=1.5 \
    --edm_sigma_min=0.02 \ 
    --edm_model=helmhontz \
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
- `--pde_loss_scaling`: PDE Loss weight, `1e-3` recommended for Helmholtz
- `--duration`: 20~30M images typical for Helmholtz

#### Wave Number Handling:
If your data uses $k \neq 1$, you may need to modify `guidance/pde.py`:
```python
# In HelmholtzResidual class
self.k = 1.0  # Change this to match your data generation
```

#### Training Time:
About 10~15 hours (2× A100 GPUs)

#### Output:
- Final model: `./path/to/your/logs/helmholtz_phys_instruct/network-snapshot.pkl`

---

### 2.4 Evaluation Method: DiffusionPDE

#### Prerequisites:
- EDM Teacher model

#### Command:
```bash
python sample_eval.py \
    --pkl=./path/to/your/logs/helmholtz_edm/network-snapshot.pkl \
    --pde=helmholtz \
    --num_steps=200 \
    --init_sigma=80 \
    --zeta_pde=0.03 \
    --pde_ratio=0.8 \
    --samples=1280 \
    --batch=64 \
    --save_mat=./path/to/your/helmholtz_diffusionpde.mat \
    --save_panel=./path/to/your/helmholtz_diffusionpde.png
```

#### Key Parameters:
- `--num_steps`: 200 steps for DiffusionPDE
- `--init_sigma`: 80 for high-noise initialization
- `--zeta_pde`: 0.03 is balanced for Helmholtz
- `--pde_ratio`: 0.8 (guidance in last 20% of steps)
- `--samples`: 1280 for evaluation

#### Guidance Behavior:
- Computes $\nabla_u \text{Residual}$ considering both $\Delta u$ and $k^2 u$ terms
- Guides samples toward correct oscillation frequency
- Particularly effective for:
  - Ensuring proper phase relationships
  - Correcting oscillation amplitude
  - Maintaining boundary conditions

#### Output:
- `.mat` file: Generated source-solution pairs and residuals
- `.png` file: Visualization showing oscillatory patterns

---

### 2.5 Evaluation Method: CoCoGen

#### Command:
```bash
python sample_eval.py \
    --pkl=./path/to/your/logs/helmholtz_edm/network-snapshot.pkl \
    --pde=helmholtz \
    --num_steps=200 \
    --init_sigma=80 \
    --zeta_pde=0.03 \
    --pde_ratio=0.8 \
    --co_step=10 \
    --samples=1280 \
    --batch=64 \
    --save_mat=./path/to/your/helmholtz_cocogen.mat
```

#### Key Parameters:
- Basic parameters same as DiffusionPDE
- `--co_step`: 10 additional refinement steps

#### CoCoGen Advantage for Helmholtz:
- Iterative refinement helps correct phase errors
- Reduces amplitude mismatches in oscillatory regions
- Improves satisfaction of Helmholtz PDE globally

#### Performance:
Typically 10~20% residual reduction compared to DiffusionPDE, especially beneficial for high-frequency components.

---

### 2.6 Phys-Instruct Inference

#### Using Trained Few-step Model:
```bash
python sample_eval.py \
    --pkl=./path/to/your/logs/helmholtz_phys_instruct/network-snapshot.pkl \
    --pde=helmholtz \
    --num_steps=4 \
    --init_sigma=1.5 \
    --samples=1280 \
    --batch=64 \
    --save_mat=./path/to/your/helmholtz_phys_instruct_4step.mat
```

#### Key Parameters:
- `--num_steps`: 4 (or training target)
- `--init_sigma`: 1.5 (lower noise for few-step)

#### Performance:
- **Speed**: 4 steps vs EDM 200 steps = **50× speedup**
- **Accuracy**: PDE residual comparable to DiffusionPDE/CoCoGen
- **Oscillation Preservation**: Successfully maintains oscillatory structure

---

## 3. Results

Generated `.mat` file contains:
- `all_gen`: Generated samples (N, 128, 128, 2)
  - Channel 0: Generated source $f$
  - Channel 1: Generated solution $u$
- `pde_residual`: Corresponding PDE residuals

**Physical Checks:**
- **Oscillation Frequency**: Should match $k$ (count waves per unit length)
- **Boundary Behavior**: Check if boundary conditions are satisfied
- **Smoothness**: Solution should be smooth (no checkerboard patterns)
- **Symmetry**: If source has symmetry, solution should too

**Visualization Tips:**
```python
import matplotlib.pyplot as plt
import numpy as np
import scipy.io

# Load generated data
data = scipy.io.loadmat('./path/to/your/helmholtz_phys_instruct_4step.mat')
samples = data['all_gen']

# Plot a few samples
fig, axes = plt.subplots(3, 4, figsize=(16, 12))
for i in range(3):
    # Source term
    axes[i, 0].imshow(samples[i, :, :, 0], cmap='viridis')
    axes[i, 0].set_title(f'Sample {i+1}: Source f')
    axes[i, 0].axis('off')
    
    # Solution
    axes[i, 1].imshow(samples[i, :, :, 1], cmap='RdBu_r')
    axes[i, 1].set_title(f'Sample {i+1}: Solution u')
    axes[i, 1].axis('off')
    
    # 1D cross-section
    axes[i, 2].plot(samples[i, 64, :, 1])
    axes[i, 2].set_title('u along y=0.5')
    axes[i, 2].grid(True)
    
    # Frequency spectrum
    u_fft = np.fft.fft2(samples[i, :, :, 1])
    u_fft_abs = np.fft.fftshift(np.abs(u_fft))
    axes[i, 3].imshow(np.log(u_fft_abs + 1), cmap='hot')
    axes[i, 3].set_title('Frequency Spectrum')
    axes[i, 3].axis('off')

plt.tight_layout()
plt.savefig('./helmholtz_visualization.png', dpi=150)
plt.show()
```

---

## 4. Helmholtz-Specific Considerations

### 4.1 Wave Number Selection
- **Small $k$** ($k < 1$): Behaves like Poisson, easier to solve
- **Medium $k$** ($k \approx 1$): Balanced oscillations, good for learning
- **Large $k$** ($k > 5$): Highly oscillatory, requires fine mesh and careful training

### 4.2 Numerical Dispersion
- Finite difference methods can introduce numerical dispersion
- **Rule of thumb**: Need $\sim 10$ grid points per wavelength
- For 128×128 with $k=1$: wavelength $\lambda = 2\pi/k \approx 6.28$ → 20 grid points ✓

### 4.3 Resonance and Ill-posedness
- Some $(k, \Omega)$ combinations lead to resonance (non-unique solutions)
- Ensure data generation used stable parameter regime
- If resonance occurs, add small damping term

### 4.4 Absorbing Boundary Conditions
- Alternative to Dirichlet: Sommerfeld radiation condition
- More realistic for wave problems
- Requires modification of data generation and PDE residual computation

---

## 5. Advanced Topics

### 5.1 Frequency Domain Analysis
For oscillatory solutions, frequency analysis is essential:

```python
# Compute 2D FFT and analyze
u = generated_solution  # (128, 128)
u_fft = np.fft.fft2(u)
frequencies = np.fft.fftfreq(128)

# Check if dominant frequency matches k
dominant_freq = frequencies[np.argmax(np.abs(u_fft))]
print(f"Dominant frequency: {dominant_freq:.3f}, Expected: {k/(2*np.pi):.3f}")
```

### 5.2 Multi-frequency Training
To train on multiple $k$ values:
1. Generate datasets with different $k$
2. Mix during training or use conditional model
3. Modify PDE residual to handle variable $k$

### 5.3 Comparison with Analytical Solutions
For simple sources (point, plane wave), analytical solutions exist:
- **Point source**: $u(r) = \frac{1}{4} H_0^{(1)}(kr)$ (Hankel function)
- **Plane wave**: $u = A e^{i k \cdot x}$
- Use for quantitative validation

---

## 6. FAQ

**Q: How to speed up training?**
- Use more GPUs (`--nproc_per_node=4`)
- Mixed precision may help for 128×128

**Q: Out of memory?**
- Reduce `--batch-gpu` to 16 or 24
- Use gradient checkpointing

**Q: PDE residual not decreasing?**
- Verify $k$ value matches between data and code
- Check `--pde_loss_scaling` (try 5e-4 or 2e-3)
- Ensure normalization preserves oscillatory structure

**Q: Generated solutions lack oscillations?**
- Increase training duration
- Check if training data has sufficient diversity
- Verify $k \neq 0$ in data generation

**Q: Solutions have wrong frequency?**
- **Critical**: Verify $k$ in `HelmholtzResidual` matches data generation
- Check normalization didn't distort wavelength
- Ensure grid spacing is correctly interpreted

**Q: Difference from Poisson?**
- Helmholtz has $+k^2 u$ term (wave-like vs diffusive)
- Solutions are oscillatory, not monotonic
- Requires finer spatial resolution for same accuracy

