#!/usr/bin/env python3
"""Evaluate a trained Darcy model on a dataset.

Computes relative L2 error in physical space and optional PDE residual.
Saves results to JSON.
"""

import os
import time
import json
import pickle
import numpy as np
import torch
import h5py
import click
import dnnlib
import glob

# Optional plotting
try:
    import matplotlib.pyplot as plt
    from matplotlib import colors
    HAS_PLT = True
except Exception:
    HAS_PLT = False

from torch_utils import distributed as dist
import torch.distributed as dist_torch

from guidance.pde import (
    DarcyResidual,
)

LIMIT_N_PLOT_SAMPLES = 4


def _find_latest_model(path_str: str) -> str:
    """Find the latest .pkl model file based on the input path string.
    
    Args:
        path_str: A directory path, a file path, or a glob pattern.
    
    Returns:
        The path to the latest .pkl file found.
    
    Raises:
        FileNotFoundError: If no .pkl files are found.
    """
    if os.path.isfile(path_str) and path_str.endswith('.pkl'):
        return path_str

    candidates = []
    
    # If it's a directory, assume recursive search for .pkl
    if os.path.isdir(path_str):
        candidates = glob.glob(os.path.join(path_str, "**", "*.pkl"), recursive=True)
    else:
        # It's a pattern
        matches = glob.glob(path_str, recursive=True)
        for m in matches:
            if os.path.isfile(m) and m.endswith('.pkl'):
                candidates.append(m)
            elif os.path.isdir(m):
                candidates.extend(glob.glob(os.path.join(m, "**", "*.pkl"), recursive=True))
    
    pkl_files = [f for f in candidates if f.endswith('.pkl')]
    
    if not pkl_files:
        raise FileNotFoundError(f"No .pkl files found matching: {path_str}")

    # Sort by modification time
    latest_file = max(pkl_files, key=os.path.getmtime)
    print(f"Found latest model: {latest_file}")
    return latest_file


#----------------------------------------------------------------------------
# PDE Registry
#----------------------------------------------------------------------------

PDE_REGISTRY = {
    'darcy': {
        'class': DarcyResidual,
        'kwargs': {'postprocess_input': True, 'discretize_a': False, 'domain_length': 1, 'pixels_per_dim': 32},
    },
}


def build_pde_fn(pde_name, device):
    """Build PDE residual module."""
    if pde_name is None:
        return None
    if pde_name not in PDE_REGISTRY:
        available = ', '.join(PDE_REGISTRY.keys())
        raise ValueError(f"Invalid PDE '{pde_name}'. Available: {available}")
    
    cfg = PDE_REGISTRY[pde_name]
    kwargs = dict(cfg['kwargs'])
    kwargs['device'] = device
    return cfg['class'](**kwargs)


#----------------------------------------------------------------------------
# Visualization
#----------------------------------------------------------------------------
def visualize_cond_gt_pred_loss(cond, gt, pred, loss_map, out_path, limit_n=LIMIT_N_PLOT_SAMPLES):
    if not HAS_PLT:
        return

    cond = cond.detach().cpu()
    gt = gt.detach().cpu()
    pred = pred.detach().cpu()
    loss_map = loss_map.detach().cpu()

    num_samples = min(limit_n, cond.shape[0])
    _, axes = plt.subplots(num_samples, 4, figsize=(4 * 4, 4 * num_samples))
    if num_samples == 1:
        axes = np.expand_dims(axes, axis=0)

    for i in range(num_samples):
        im0 = axes[i, 0].imshow(cond[i, 0], cmap='jet')
        axes[i, 0].set_title(f'Sample {i+1} - cond')
        plt.colorbar(im0, ax=axes[i, 0], fraction=0.046, pad=0.04)

        im1 = axes[i, 1].imshow(gt[i, 0], cmap='jet')
        axes[i, 1].set_title('ground truth')
        plt.colorbar(im1, ax=axes[i, 1], fraction=0.046, pad=0.04)

        im2 = axes[i, 2].imshow(pred[i, 0], cmap='jet')
        axes[i, 2].set_title('prediction')
        plt.colorbar(im2, ax=axes[i, 2], fraction=0.046, pad=0.04)

        lm = loss_map[i, 0]
        vmin = float(lm.min().item())
        vmax = float(lm.max().item()) + 1e-8
        if vmax > 10 * max(vmin, 1e-8):
            norm = colors.LogNorm(vmin=max(vmin, 1e-8), vmax=vmax)
        else:
            norm = None
        im3 = axes[i, 3].imshow(lm, cmap='jet', norm=norm)
        axes[i, 3].set_title('loss map')
        plt.colorbar(im3, ax=axes[i, 3], fraction=0.046, pad=0.04)

    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path)
    plt.close()


# Utility: gather numpy arrays from all ranks
#
def all_gather_np(arr: np.ndarray):
    """Gather numpy array from all ranks."""
    world = dist.get_world_size()
    if world == 1:
        return arr
    gathered = [None for _ in range(world)]
    dist_torch.all_gather_object(gathered, arr)
    return np.concatenate(gathered, axis=0)


def load_ema_network(pkl_path, device):
    """Load EMA network from pickle."""
    if dist.get_rank() != 0:
        dist_torch.barrier()
    with dnnlib.util.open_url(pkl_path, verbose=(dist.get_rank() == 0)) as f:
        data = pickle.load(f)
    if dist.get_rank() == 0:
        dist_torch.barrier()

    net = data['ema'] if isinstance(data, dict) and 'ema' in data else data
    net = net.to(device).eval().requires_grad_(False)
    return net


#----------------------------------------------------------------------------
# Main evaluation
#----------------------------------------------------------------------------
@torch.no_grad()
def run_eval(args):
    """Run evaluation on dataset."""
    dist.init()
    device = torch.device(args.device)
    torch.backends.cudnn.benchmark = True

    net = load_ema_network(args.network, device=device)
    rf = build_pde_fn(args.pde, device=device) if args.pde else None

    # Load HDF5 data
    if not os.path.isfile(args.datapath):
        raise FileNotFoundError(f"datapath not found: {args.datapath}")

    with h5py.File(args.datapath, "r") as f:
        a_np = f[args.a_key][:]
        u_np = f[args.u_key][:]

    # Handle 4D -> 3D squeeze
    if a_np.ndim == 4 and a_np.shape[-1] == 1:
        a_np = a_np[..., 0]
    if u_np.ndim == 4 and u_np.shape[-1] == 1:
        u_np = u_np[..., 0]
    assert a_np.ndim == 3 and u_np.ndim == 3, "Expected (N,H,W) arrays in HDF5."

    N = a_np.shape[0]
    if args.offset >= N:
        raise ValueError(f"offset={args.offset} >= N={N}")

    eval_N = min(args.max_eval_samples, N - args.offset)
    idx = np.arange(args.offset, args.offset + eval_N)

    # Shard across ranks
    rank = dist.get_rank()
    world = dist.get_world_size()
    idx_local = idx[rank::world]

    a_phys = a_np[idx_local]
    u_phys = u_np[idx_local]

    # Physical -> network scale
    a_net = a_phys * args.a_scale + args.a_bias
    u_net = u_phys * args.u_scale + args.u_bias

    cond_net = torch.from_numpy(a_net).float().unsqueeze(1).to(device)
    gt_net = torch.from_numpy(u_net).float().unsqueeze(1).to(device)
    cond_phys = torch.from_numpy(a_phys).float().unsqueeze(1).to(device)
    gt_phys = torch.from_numpy(u_phys).float().unsqueeze(1).to(device)

    B, _, H, W = cond_net.shape

    # Class labels
    if getattr(net, "label_dim", 0) > 0:
        labels = torch.zeros(B, net.label_dim, device=device)
    else:
        labels = None

    # Output directory
    out_dir = args.outdir
    if dist.get_rank() == 0:
        os.makedirs(out_dir, exist_ok=True)

    # Single evaluation (no multiple z)
    z = args.init_sigma * torch.randn(B, args.img_channels, H, W, device=device)
    sigmas = args.init_sigma * torch.ones(B, 1, 1, 1, device=device)

    # For EDM: forward pass without conditioning
    # The model generates both a (coefficient) and u (solution) channels
    pred_full = net(z, sigmas, labels)
    pred_u_net = pred_full[:, args.u_channel:args.u_channel+1, :, :]

    # Network -> physical scale
    pred_u_phys = (pred_u_net - args.u_bias) / args.u_scale

    # Per-sample relative L2 in physical scale
    pred_flat = pred_u_phys.view(B, -1)
    gt_flat = gt_phys.view(B, -1)
    rel_vec = (torch.norm(pred_flat - gt_flat, dim=1) /
               (torch.norm(gt_flat, dim=1) + 1e-12))

    rel_vec_np = rel_vec.detach().cpu().numpy()
    rel_all = all_gather_np(rel_vec_np)
    rel_mean = float(rel_all.mean())
    rel_std = float(rel_all.std(ddof=1) if len(rel_all) > 1 else 0.0)

    # PDE residual
    pde_mean = None
    pde_std = None
    if rf is not None:
        x_for_pde = torch.cat([cond_net, pred_u_net], dim=1)
        residual = rf(x_for_pde)
        if residual.ndim == 4:
            pde_vec = residual.float().square().mean(dim=[1, 2, 3]).sqrt()
        else:
            pde_vec = residual.float().square().mean(dim=[1, 2]).sqrt()

        pde_vec_np = pde_vec.detach().cpu().numpy()
        pde_all = all_gather_np(pde_vec_np)
        pde_mean = float(pde_all.mean())
        pde_std = float(pde_all.std(ddof=1) if len(pde_all) > 1 else 0.0)

    # Visualization (rank 0 only)
    if args.save_plots and dist.get_rank() == 0:
        loss_map = (pred_u_phys - gt_phys).float().pow(2)
        plot_path = os.path.join(out_dir, "eval_samples.png")
        visualize_cond_gt_pred_loss(cond_phys, gt_phys, pred_u_phys, loss_map, plot_path)

    # Summary output (rank 0 only)
    if dist.get_rank() == 0:
        summary = {
            "timestamp": time.time(),
            "network": args.network,
            "datapath": args.datapath,
            "offset": int(args.offset),
            "max_eval_samples": int(args.max_eval_samples),
            "init_sigma": float(args.init_sigma),
            "rel_l2_phys_mean": rel_mean,
            "rel_l2_phys_std": rel_std,
        }

        if rf is not None:
            summary.update({
                "pde_residual_l2_mean": pde_mean,
                "pde_residual_l2_std": pde_std,
                "pde": args.pde,
            })
        else:
            summary["pde"] = None

        with open(os.path.join(out_dir, "eval_summary.json"), "w") as f:
            json.dump(summary, f, indent=2)

        print("\n[Eval Summary]")
        for k, v in summary.items():
            if isinstance(v, float):
                print(f"  {k}: {v:.6e}")
            else:
                print(f"  {k}: {v}")


#----------------------------------------------------------------------------
# Click interface
#----------------------------------------------------------------------------

@click.command()
@click.option('--network', type=str, required=True, help='Path to network .pkl')
@click.option('--datapath', type=str, required=True, help='HDF5 dataset path')
@click.option('--outdir', type=str, default='./res', help='Output directory')
@click.option('--device', type=str, default='cuda', help='cuda or cpu')

# Dataset keys
@click.option('--a_key', type=str, default='thresh_a_data', help='HDF5 key for condition')
@click.option('--u_key', type=str, default='thresh_p_data', help='HDF5 key for ground truth')

# Slicing
@click.option('--offset', type=int, default=0, help='Start index')
@click.option('--max_eval_samples', type=int, default=100, help='Number of samples')

# Model IO
@click.option('--img_channels', type=int, default=2, help='Input z channels')
@click.option('--u_channel', type=int, default=1, help='Output u channel index')

# Sampling
@click.option('--init_sigma', type=float, required=True, help='Noise level')

# Normalization (must match training)
@click.option('--a_scale', type=float, default=0.2, help='Condition scale')
@click.option('--a_bias', type=float, default=-1.5, help='Condition bias')
@click.option('--u_scale', type=float, default=75.0, help='Target scale')
@click.option('--u_bias', type=float, default=-0.9, help='Target bias')

# PDE residual
@click.option('--pde', type=click.Choice(['darcy', 'burgers', 'kolmogorov', 'helmholtz', 'poisson']), default=None, help='PDE residual')
@click.option('--save_plots', is_flag=True, help='Save visualization panel')

def main(**kwargs):
    """Evaluate a trained diffusion model."""
    opts = dnnlib.EasyDict(kwargs)
    
    # Resolve network path using the glob logic
    try:
        opts.network = _find_latest_model(opts.network)
    except FileNotFoundError as e:
        # Fallback or allow error to propagate later, but print warning
        print(f"Warning: {e}")

    torch.multiprocessing.set_start_method('spawn')
    
    dist.print0('Evaluation options:')
    dist.print0(json.dumps(opts, indent=2))
    dist.print0()
    
    run_eval(opts)


#----------------------------------------------------------------------------

if __name__ == "__main__":
    main()

#----------------------------------------------------------------------------
