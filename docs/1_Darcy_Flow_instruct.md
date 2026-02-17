[中文版本](1_Darcy_Flow_instruct_CN.md) | [English](1_Darcy_Flow_instruct.md)

# Darcy Flow Experimental Guide

## 0. Quick Navigation

- **Beginner's Recommendation**: First read [0_ReadMeFirst.md](0_ReadMeFirst.md) to understand the basic concepts of the 5 methods.
- **Document Structure**: Data Generation → Training/Inference for Each Method → Result Comparison

---

## 1. Problem Background & Data Generation

### 1.1 Physical Equation
We consider the static Darcy Flow equation on a 2D unit square:

$$
-\nabla \cdot (a(x) \nabla u(x)) = f(x), \quad x \in (0,1)^2
$$

Where:
- $a(x)$ is the diffusion coefficient (permeability field), with values in range [3, 12] (binary).
- $u(x)$ is the solution we need to solve (fluid pressure).
- $f(x) \equiv 1$ is the source term.
- Boundary condition: Dirichlet boundary condition $u(x)=0$ on $\partial \Omega$.

### 1.2 Data Generation Steps

#### Step 1: Generate Raw Data
Run Python script to generate coefficient field $a(x)$ and solve for $u(x)$.

```bash
cd gen_data/static
python gen_darcy.py --out_dir ./your_data_path
# Default: generate 10000 samples at 32x32, save 7 files (70000 total samples)
```

**Command-line Parameter Options**:
- `--out_dir` (required): Output directory for HDF5 files
- `--N`: Samples per file (default: 10000)
- `--S`: Spatial resolution SxS (default: 32)
- `--reps`: Number of output files (default: 7)
- `--use_gaussian`: Use Gaussian random field (default: False, uses power-law)
- `--alpha`: Power-law exponent (default: 3.5)
- `--tau`: Power-law frequency cutoff (default: 0.4)
- `--ell`: Gaussian correlation length in pixels (default: 5.0)
- `--sigma`: Lognormal contrast scaling (default: 0.5)
- `--base_seed`: Random seed for reproducibility (default: 12345)
- `--compress/--no_compress`: Enable/disable gzip compression (default: enabled)
- `--solver`: Choose 'spsolve' or 'cg' (default: spsolve)

**Example with custom parameters**:
```bash
python gen_darcy.py --out_dir ./path/to/your/dataset/darcy/ --N 10000 --S 32 --reps 7 --use_gaussian --ell 3.5 --sigma 0.5
```

**Parameter Modifications** (if you need different scale data):
- Use command-line arguments (see examples above) to customize generation
- `N`: Samples per batch
- `S`: Resolution (32 recommended)
- `reps`: Number of output files (default 7 files, total 70000 samples)

#### Step 2: Data Preprocessing & Merging
Merge multiple `.h5` files and normalize.

```bash
cd ../../  # Return to root directory
python merge_data.py
```

**Check merge_data.py paths**:
- Input: `./path/to/your/lowresdata/10000-32-32_{j}.h5` (5 files containing $a$ and $u$)
- Output: `./path/to/your/data/Darcy-merged/merge_{i}.npy` (50000 samples)
- Data format: (32, 32, 2), where channel 0 = $a$, channel 1 = $u$
- Normalization: $a_{\text{norm}} = a \times 0.2 - 1.5$, $u_{\text{norm}} = u \times 75 - 0.9$ (range [-1, 1])

**Output Check**:
```bash
ls -lh ./path/to/your/data/Darcy-merged/ | head -10
# Should see 50000 .npy files
```

---

## 2. Method Training & Inference

### 2.1 EDM (Teacher Model) Training

#### Command:

For two GPUs (set --nproc_per_node for different # GPUs), please run:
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
or (for single GPU)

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

#### Key Parameters:
- `--data`: Data directory (contains merge_*.npy files)
- `--batch`: Total batch size = 64 (2 GPUs × 32)
- `--ema`: EMA decay, 0.05 is standard
- `--snap`: Save checkpoint every 50 ticks (500K images)

#### Output:
- Final model: `./path/to/your/logs/darcy_edm/network-snapshot.pkl`
- Intermediate checkpoints: `./path/to/your/logs/darcy_edm/network-*.pkl`

#### Pretrained Model Alternative:
If you don't want to train yourself, download `darcy_edm.pkl` from [Google Drive](https://drive.google.com/drive/folders/17wCFP9c0uybhqYIeDsA9bblaycSQ_Ro2?usp=drive_link).

---

### 2.2 PIDM (Physics-Informed Diffusion) Training

#### Command:
```bash
torchrun --standalone --nproc_per_node=2 pidm_train.py \
    --outdir=./path/to/your/logs/darcy_pidm \
    --data=./path/to/your/Darcy-merged/ \
    --pde=darcy \
    --pde-weight=1e-4 \
    --arch=ddpmpp \
    --batch=64 \
    --batch-gpu=32 \
    --duration=200 \
    --ema=0.05
```

#### Key Parameters:
- `--pde`: Specify PDE type as `darcy`
- `--pde-weight`: PDE Loss weight. **Important**: Setting too large (>1e-3) causes training instability. Recommend starting from `1e-4`.

#### Training Monitoring:
Training logs will show `pde_loss` and `main_loss`. Ideally, both should grow in balance.

#### Output:
- `./path/to/your/network-snapshot.pkl`

---

### 2.3 Phys-Instruct Distillation Training ⭐

#### Prerequisites:
- EDM Teacher model (`./path/to/your/network-snapshot.pkl` or downloaded `darcy_edm.pkl`)
- Data preprocessing completed

#### Command:
```bash
torchrun --standalone --nproc_per_node=2 fix_t_train.py \
    --outdir=./path/to/your/logs/darcy_phys_instruct \
    --data=./path/to/your/Darcy-merged/ \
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

#### Key Parameters:
- `--edm_model`: Key to teacher model path (`.pkl` file)
- `--pde_loss_scaling`: PDE Loss weight, `5e-3` is recommended for Darcy
- `--num_step`: Steps Teacher EDM uses when computing distribution matching, typically 1-4
- `--duration`: Distillation typically requires only 10~20M images

#### Training Time:
About 4~8 hours (2× A100 GPUs)

#### Output:
- Final model: `./path/to/your/logs/darcy_phys_instruct/network-snapshot.pkl` (usable for 1~4 step inference)

---

## 2.0 Quick Start: Using Pretrained Models

If you don't want to train from scratch, you can download pretrained models from [Google Drive](https://drive.google.com/drive/folders/17wCFP9c0uybhqYIeDsA9bblaycSQ_Ro2?usp=drive_link) and directly run evaluations.

### Step 1: Download Pretrained Models

Install gdown if you haven't:
```bash
pip install gdown
```

Download all models:
```bash
mkdir -p ./path/to/your/logs/pretrained
cd ./path/to/your/logs/pretrained
gdown --folder https://drive.google.com/drive/folders/17wCFP9c0uybhqYIeDsA9bblaycSQ_Ro2
```

### Step 2: Verify Downloads

Check that files are complete:
```bash
ls -lh ./path/to/your/logs/pretrained/
# Should see:
# darcy_teacher.pkl (213 MB)
# darcy_pidm.pkl (213 MB)
# darcy_distilled_4step.pkl (426 MB)
# darcy_forward.pkl (299 MB)
```

### Step 3: Run Evaluations

Now proceed to sections 2.4-2.7 below, using the pretrained models instead of self-trained ones. Replace model paths like:
- `./path/to/your/logs/darcy_edm/network-snapshot.pkl` → `./path/to/your/logs/pretrained/darcy_teacher.pkl`
- `./path/to/your/logs/darcy_phys_instruct/network-snapshot.pkl` → `./path/to/your/logs/pretrained/darcy_distilled_4step.pkl`

---

### 2.4 Evaluation Method: DiffusionPDE

#### Prerequisites:
- EDM Teacher model (`./path/to/your/logs/darcy_edm/network-snapshot.pkl` or downloaded `darcy_teacher.pkl`)

#### Method A: Using Configuration Script (Recommended) ✨

The easiest way - script automatically finds the latest trained model:

```bash
python ./scripts/run_sample_eval.py --config ./configs/sample_eval_diffusionpde.yaml
```

This uses the config file at `configs/sample_eval_diffusionpde.yaml` which contains:
- Model path pattern: `./path/to/your/logs/darcy*` (automatically finds latest model)
- All necessary evaluation parameters
- Output directory settings

#### Method B: Direct Command with Self-trained Model (Advanced Users)

If you prefer more control and have trained your own EDM model:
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

#### Method C: Direct Command with Pretrained Model

If you downloaded the pretrained `darcy_teacher.pkl`:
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

#### Key Parameters:
- `--num_steps`: Sampling steps (200 recommended for DiffusionPDE)
- `--init_sigma`: Initial noise standard deviation, 80 corresponds to EDM's high-noise initialization
- `--zeta_pde`: PDE gradient guidance weight (0.01~0.1 range, 0.03 is balanced)
- `--pde_ratio`: When to start guidance (0.8 means last 20% of steps introduce PDE)
- `--samples`: Number of samples to generate (1280 recommended for statistical evaluation)

#### Output:
- `.mat` file: Generated samples and computed PDE residuals
- `.png` file: Visualization results (heatmaps of first few samples)

---

### 2.5 Evaluation Method: CoCoGen

#### Method A: Using Configuration Script (Recommended) ✨

```bash
python ./scripts/run_sample_eval.py --config ./configs/sample_eval_cocogen.yaml
```

#### Method B: Direct Command with Self-trained Model (Advanced Users)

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

#### Method C: Direct Command with Pretrained Model

If you downloaded the pretrained `darcy_teacher.pkl`:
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

#### Key Parameters:
- Basic parameters same as DiffusionPDE
- `--co_step`: Additional refinement steps (10 steps recommended)

#### Performance:
Typically reduces PDE residual by 10~20% compared to DiffusionPDE, at the cost of 10 extra sampling steps.

---

### 2.6 Phys-Instruct Inference

#### Method A: Using Configuration Script (Recommended) ✨

```bash
python ./scripts/run_sample_eval.py --config ./configs/sample_eval_4step.yaml
```

#### Method B: Direct Command with Self-trained Model (Advanced Users)

Using Your Trained Few-step Model:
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

#### Method C: Direct Command with Pretrained Model

If you downloaded the pretrained `darcy_distilled_4step.pkl`:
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

#### Key Parameters:
- `--num_steps`: Set to 4 (or your training target steps)
- `--init_sigma`: 1.5 (Phys-Instruct uses lower initial noise)
- Other parameters same as above

#### Performance:
- **Speed**: 4 steps vs EDM 200 steps = **50× speedup**
- **Accuracy**: PDE residual comparable to or better than DiffusionPDE/CoCoGen

---

### 2.7 Evaluation: Darcy Forward Model (Optional)

For evaluating the model's ability to solve Darcy flow given coefficient field:

```bash
python ./eval_darcy_forward.py \
    --network ./path/to/your/logs/darcy* \
    --datapath ./path/to/your/test_data.h5 \
    --init_sigma 1.5 \
    --pde darcy \
    --save_plots
```

#### With Pretrained Model:

```bash
python ./eval_darcy_forward.py \
    --network ./path/to/your/logs/pretrained/darcy_teacher.pkl \
    --datapath ./path/to/your/test_data.h5 \
    --init_sigma 1.5 \
    --pde darcy \
    --save_plots
```

#### Key Parameters:
- `--network`: Path pattern to model (supports glob patterns like `./path/to/your/logs/darcy*` to auto-find latest)
- `--datapath`: Path to HDF5 test data
- `--init_sigma`: Noise level (1.5 for forward evaluation)
- `--save_plots`: Save visualization plots to `./path/to/your/res/`

#### Output:
- Relative L2 error in physical space
- PDE residual metrics
- Visualization plots (if `--save_plots` is enabled)

---

## 3. Results

Generated `.mat` file contains:
- `all_gen`: Generated samples (N, 32, 32, 2)
  - Channel 0: Generated coefficient $a$
  - Channel 1: Generated solution $u$
- `pde_residual`: Corresponding PDE residual values

---

## 4. Downstream Tasks (Optional)

### 4.1 ControlNet: Given Coefficient Predict Solution

```bash
python ./scripts/run_control_train.py --config ./configs/control_train_2gpu.yaml
```

This method freezes the Phys-Instruct 1 step backbone and only trains an additional ControlNet branch, learning to predict $u$ conditioned on $a$.

---

## 5. FAQ

**Q: How to speed up training?**
- Increase number of GPUs (`--nproc_per_node=4`)
- Reduce batch size (`--batch=32`) to allow more GPUs to participate in data parallelism

**Q: Out of memory?**
- Reduce `--batch` and `--batch-gpu`
- Enable gradient accumulation (see `--grad-accum` in script)

**Q: PDE residual not decreasing?**
- Check if `--pde_loss_scaling` is too small (try 1e-2)
- Ensure data normalization is correct (see 1.2 Step 2)

**Q: Can I use a different Teacher?**
- Yes. `--edm_model` accepts any `.pkl` file. Recommend using EDM trained on the same dataset.

