# sample_eval.py
# Evaluate a distilled GEMA checkpoint by sampling and computing mean PDE residual.
#
# NEW:
#   - supports BOTH:
#       (1) edm multi-step sampling 
#       (2) one-step sampling: init-noise -> x0 in one forward pass
#   - one-step ALSO supports PDE guidance/refine:
#       (a) optional "guidance" on the output x (gradient step(s) on x to reduce PDE residual)
#       (b) reuse --co_step as extra PDE-only refinement steps after sampling (works for both modes)
#
# Usage examples:
#   # EDM (as before)
#   python sample_eval.py --pkl ... --pde darcy --init_sigma 80 --num_steps 20 --zeta_pde 0.0
#
#   # One-step (no PDE)
#   python sample_eval.py --pkl ... --pde darcy --one_step 1 --init_sigma 1.5
#
#   # One-step + PDE guidance steps on output
#   python sample_eval.py --pkl ... --pde darcy --one_step 1 --init_sigma 1.5 --zeta_pde 1e-3 --one_step_pde_steps 5
#
#   # One-step + PDE guidance + extra refinement (CoCoGen-style)
#   python sample_eval.py --pkl ... --pde darcy --one_step 1 --init_sigma 1.5 --zeta_pde 1e-3 --one_step_pde_steps 3 --co_step 10

import os, time, json, pickle, argparse
import numpy as np
import torch
import dnnlib
import tqdm
import scipy.io as sio
from functools import partial

# --- optional but handy for a quick panel ---
try:
    import matplotlib.pyplot as plt
    from matplotlib import colors
    from mpl_toolkits.axes_grid1.inset_locator import inset_axes
    HAS_PLT = True
except Exception:
    HAS_PLT = False

from guidance.pde import DarcyResidual, BurgersResidual, HelmholtzResidual, PoissonResidual, NSNonboundedResidual


# -----------------------------
# Utilities
# -----------------------------
def _build_pde_guidance(pde_name, device):
    """Build residual module + postprocess function for evaluation plots."""
    if pde_name is None:
        return None, None, None

    # Configuration registry for all supported PDEs
    pde_registry = {
        'darcy': {
            'class': DarcyResidual,
            'kwargs': {'postprocess_input': True, 'discretize_a': False, 'domain_length': 1, 'pixels_per_dim': 32, 'device': device},
            'pde_kwargs': {'postprocess_input': True, 'discretize_a': True, 'domain_length': 1, 'pixels_per_dim': 32, 'device': device},
            'postprocess_method': '_postprocess',
        },
        'burgers': {
            'class': BurgersResidual,
            'kwargs': {'postprocess_input': True, 'domain_length': 1, 'pixels_per_dim': 128, 'device': device},
            'pde_kwargs': {'postprocess_input': True, 'domain_length': 1, 'pixels_per_dim': 128, 'device': device},
            'postprocess_method': 'postprocess_burgers',
        },
        'helmholtz': {
            'class': HelmholtzResidual,
            'kwargs': {'postprocess_input': True, 'domain_length': 1, 'pixels_per_dim': 128, 'k': 1, 'device': device},
            'pde_kwargs': {'postprocess_input': True, 'domain_length': 1, 'pixels_per_dim': 128, 'k': 1, 'device': device},
            'postprocess_method': 'postprocess_helmholtz',
        },
        'poisson': {
            'class': PoissonResidual,
            'kwargs': {'postprocess_input': True, 'domain_length': 1, 'pixels_per_dim': 32, 'device': device},
            'pde_kwargs': {'postprocess_input': True, 'domain_length': 1, 'pixels_per_dim': 32, 'device': device},
            'postprocess_method': 'postprocess_poisson',
        },
        'ns': {
            'class': NSNonboundedResidual,
            'kwargs': {'postprocess_input': True, 'domain_length': 1, 'pixels_per_dim': 64, 'device': device},
            'pde_kwargs': {'postprocess_input': True, 'domain_length': 1, 'pixels_per_dim': 64, 'device': device},
            'postprocess_method': 'postprocess_poisson',
        },
    }

    if pde_name not in pde_registry:
        available = ', '.join(pde_registry.keys())
        raise ValueError(f"Invalid PDE '{pde_name}'. Available: {available}")

    config = pde_registry[pde_name]
    pde_class = config['class']

    # Instantiate PDE module
    pf = pde_class(**config['kwargs'])

    # Extract postprocess function
    method_name = config['postprocess_method']
    if method_name == '_postprocess':
        postprocess_fn = partial(pf._postprocess)
    else:
        postprocess_fn = getattr(pf, method_name)

    # For training we only need pf; postprocess_fn for visualization.
    return pf, pf, postprocess_fn


# -----------------------------
# Panel (your current version)
# -----------------------------
if HAS_PLT and os.environ.get("DISPLAY") is None:
    plt.switch_backend("Agg")

@torch.no_grad()
def panel(
    x_final_like, residual, out_png,
    vmax_norm=1e2,
    max_rows=4,
    base_h=3.5,
    gap_h=0.2,
    gap_w_res=0.15,
    cb_width_pct="7%",
    cb_pad=0.15,
    margin_top=0.8,
    margin_bottom=0.5,
    margin_left=0.1,
    margin_right=1.5,
    cb_font=24
):
    if not HAS_PLT:
        return

    if isinstance(x_final_like, torch.Tensor):
        x4 = x_final_like.detach().cpu().float()
    else:
        x4 = torch.as_tensor(x_final_like).float()

    res = torch.as_tensor(residual).detach().cpu().float()
    if res.ndim == 3:
        res = res.unsqueeze(1)

    B, C, H, W = x4.shape
    rows = min(max_rows, B)

    rabs_all = res[:rows, 0].abs().numpy()
    valid = rabs_all[rabs_all > 0]
    vmin = float(np.percentile(valid, 1)) if len(valid) > 0 else 1e-6
    vmin = max(1e-6, vmin)
    res_norm = colors.LogNorm(vmin=vmin, vmax=vmax_norm)

    img_h = base_h
    img_w = img_h * (W / H)

    total_w = (margin_left + (2.0 * img_w) + gap_w_res + (1.0 * img_w) + margin_right)
    total_h = (margin_top + rows * img_h + (rows - 1) * gap_h + margin_bottom)

    fig = plt.figure(figsize=(total_w, total_h), facecolor="white")

    def inch_x(val): return val / total_w
    def inch_y(val): return val / total_h

    u_h = inch_y(img_h)
    u_w = inch_x(img_w)

    y_cursor = total_h - margin_top

    for i in range(rows):
        y_bot_in = y_cursor - img_h
        y_rel = inch_y(y_bot_in)

        x_curr = margin_left
        ax12 = fig.add_axes([inch_x(x_curr), y_rel, 2*u_w, u_h])
        ax12.set_axis_off()

        img1 = x4[i, 0].numpy()
        img2 = x4[i, 1].numpy()

        ax12.imshow(img1, cmap="jet", interpolation="nearest", extent=(0, W, H, 0))
        ax12.imshow(img2, cmap="jet", interpolation="nearest", extent=(W, 2*W, H, 0))
        ax12.set_xlim(0, 2*W)
        ax12.set_ylim(H, 0)
        ax12.set_aspect("equal")

        x_curr += (2.0 * img_w) + gap_w_res
        ax3 = fig.add_axes([inch_x(x_curr), y_rel, u_w, u_h])
        ax3.set_axis_off()

        rimg = res[i, 0].abs().numpy()
        im3 = ax3.imshow(rimg, cmap="jet", norm=res_norm,
                         interpolation="nearest", extent=(0, W, H, 0))
        ax3.set_xlim(0, W)
        ax3.set_ylim(H, 0)
        ax3.set_aspect("equal")

        axins = inset_axes(
            ax3,
            width=cb_width_pct,
            height="100%",
            loc='center right',
            bbox_to_anchor=(cb_pad, 0., 1, 1),
            bbox_transform=ax3.transAxes,
            borderpad=0
        )

        cb = fig.colorbar(im3, cax=axins)
        cb.ax.tick_params(labelsize=cb_font)
        cb.outline.set_visible(False)

        y_cursor -= (img_h + gap_h)

    os.makedirs(os.path.dirname(out_png) or ".", exist_ok=True)
    plt.savefig(out_png, dpi=150, pad_inches=0)
    plt.close(fig)


def load_gema(pkl_path: str, device: torch.device):
    with dnnlib.util.open_url(pkl_path, verbose=True) as f:
        data = pickle.load(f)
    if 'ema' not in data:
        raise KeyError("Checkpoint missing key 'ema' (distilled generator EMA).")
    Gema = data['ema']
    if isinstance(Gema, torch.nn.Module):
        Gema = Gema.eval().requires_grad_(False).to(device)
    else:
        raise TypeError("Loaded object for 'ema' is not a torch.nn.Module.")
    return Gema

def reduce_residual_stats(residual: torch.Tensor):
    dims = (1,2,3) if residual.ndim == 4 else (1,2)
    per_l2 = residual.float().square().mean(dim=dims).sqrt()
    per_l1 = residual.float().abs().mean(dim=dims)
    return per_l1, per_l2


def _pde_loss_from_residual_map(residual_map: torch.Tensor) -> torch.Tensor:
    # scalar loss: mean over batch of RMS over space
    dims = tuple(range(1, residual_map.ndim))
    return residual_map.float().pow(2).mean(dim=dims).sqrt().mean()


@torch.no_grad()
def _save_mat_if_needed(args, all_generated: torch.Tensor):
    if not args.save_mat:
        return
    total_samples_collected = all_generated.shape[0]
    print(f"Saving {total_samples_collected} generated samples to {args.save_mat}...")

    all_gen_np = all_generated.detach().cpu().numpy()
    save_dict = {}

    if args.pde in ['darcy', 'darcy64', 'poisson', 'helmholtz', 'ns']:
        if all_gen_np.shape[1] != 2:
            print(f"[Warning] --pde is {args.pde} but output has {all_gen_np.shape[1]} channels. Saving as 'data_final'.")
            save_dict['data_final'] = all_gen_np
        else:
            a_final = all_gen_np[:, 0, :, :]
            u_final = all_gen_np[:, 1, :, :]
            save_dict = {'a_final': a_final, 'u_final': u_final}
            print(f"  Saving keys: 'a_final' ({a_final.shape}), 'u_final' ({u_final.shape})")
    else:
        save_dict = {'data_final': all_gen_np}
        print(f"  Saving key: 'data_final' ({all_gen_np.shape})")

    try:
        sio.savemat(args.save_mat, save_dict)
        print(f"Successfully saved to {args.save_mat}")
    except Exception as e:
        print(f"[Error] Failed to save .mat file: {e}")


# -----------------------------
# Main
# -----------------------------
@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--pkl', required=True, type=str, help='Path to network-snapshot-*.pkl containing ema')
    p.add_argument('--pde', default='darcy', type=str, help='darcy|burgers|helmholtz|poisson|ns')

    # NEW: one-step switch
    p.add_argument('--one_step', type=int, default=0, help='1: do one-step sampling (init_noise -> x0); 0: use EDM multi-step')

    # one-step PDE guidance options
    p.add_argument('--one_step_pde_steps', type=int, default=0,
                   help='Number of PDE gradient steps applied to the ONE-STEP output x (0 disables). Uses --zeta_pde step size.')
    p.add_argument('--one_step_use_denoised_grad', type=int, default=1,
                   help='1: take PDE grad w.r.t. x (the output). 0: (advanced) take grad w.r.t. z then update z (usually less stable).')

    # common args
    p.add_argument('--init_sigma', default=80.0, type=float, help='Noise level used at sampling input')
    p.add_argument('--samples', default=2048, type=int, help='Total number of samples to evaluate')
    p.add_argument('--batch', default=64, type=int, help='Batch size')
    p.add_argument('--device', default='cuda', type=str)
    p.add_argument('--seed', default=0, type=int)

    # EDM sampler args
    p.add_argument('--num_steps', default=20, type=int, help='Number of sampling steps (EDM)')
    p.add_argument('--rho', default=7.0, type=float, help='Rho parameter for sigma_t schedule (EDM)')
    p.add_argument('--sigma_min', default=0.002, type=float, help='Minimum sigma_t value (EDM)')

    # visuals / saving
    p.add_argument('--save_panel', default='', type=str, help='Optional: path to save a small image panel (PNG)')
    p.add_argument('--save_mat', type=str, default="", help='Optional: Path to save all generated samples to a .mat file')

    # PDE guidance / refinement (shared)
    p.add_argument('--zeta_pde', default=0.0, type=float, help='Step size for PDE guidance (0 disables)')
    p.add_argument('--pde_ratio', default=0.0, type=float, help='EDM only: start guidance at ratio of total steps, e.g., 0.8 for last 20 percent')
    p.add_argument('--co_step', default=0, type=int, help='Extra PDE-only refinement steps after generation (works for both edm/one_step)')

    args = p.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # 1) Load model
    G = load_gema(args.pkl, device)
    C = int(getattr(G, 'img_channels', 2))
    H = int(getattr(G, 'img_resolution', 32))
    W = H
    label_dim = int(getattr(G, 'label_dim', 0))
    print(f'[GEMA] channels={C}, resolution={H}, label_dim={label_dim}')

    # 2) Build pde residual
    pde_fn, rf, postprocess_fn = _build_pde_guidance(args.pde, device)

    # 3) Sampling loop
    total = args.samples
    bs = args.batch
    n_iter = (total + bs - 1) // bs

    l1_list, l2_list = [], []
    generated_samples_list = []
    t0 = time.time()

    for it in range(n_iter):
        cur_bs = min(bs, total - it * bs)
        labels = torch.zeros(cur_bs, label_dim, device=device, dtype=torch.float32) if label_dim > 0 else None
        aug = torch.zeros(cur_bs, 9, device=device, dtype=torch.float32)

        zeta_pde = float(args.zeta_pde)
        co_step = int(args.co_step)

        # ============================================================
        # (A) ONE-STEP sampling: init noise -> x0
        # ============================================================
        if args.one_step == 1:
            # noise
            z = torch.randn(cur_bs, C, H, W, device=device, dtype=torch.float32) * float(args.init_sigma)

            # match your one-step reference: sigma_in is (B,1,1,1)
            sigma_in = torch.ones(cur_bs, 1, 1, 1, device=device, dtype=torch.float32) * float(args.init_sigma)

            # forward one-step
            if labels is None:
                x = G(z, sigma_in, None, augment_labels=aug)
            else:
                x = G(z, sigma_in, labels, augment_labels=aug)

            # ---- optional PDE "guidance" steps on the output ----
            # This is effectively PDE refinement on x (still in training space).
            if (args.one_step_pde_steps > 0) and (zeta_pde > 0.0):
                if args.one_step_use_denoised_grad == 1:
                    # refine x directly
                    x_ref = x
                    for _ in range(int(args.one_step_pde_steps)):
                        with torch.enable_grad():
                            x_cur = x_ref.detach().clone().requires_grad_(True)
                            residual_map = rf(x_cur)
                            L_pde = _pde_loss_from_residual_map(residual_map)
                            grad_x = torch.autograd.grad(L_pde, x_cur, retain_graph=False, create_graph=False)[0]
                        x_ref = (x_cur - zeta_pde * grad_x).detach()
                    x = x_ref
                else:
                    # advanced: refine z via PDE loss on x=G(z)
                    z_ref = z
                    for _ in range(int(args.one_step_pde_steps)):
                        with torch.enable_grad():
                            z_cur = z_ref.detach().clone().requires_grad_(True)
                            if labels is None:
                                x_tmp = G(z_cur, sigma_in, None, augment_labels=aug)
                            else:
                                x_tmp = G(z_cur, sigma_in, labels, augment_labels=aug)
                            residual_map = rf(x_tmp)
                            L_pde = _pde_loss_from_residual_map(residual_map)
                            grad_z = torch.autograd.grad(L_pde, z_cur, retain_graph=False, create_graph=False)[0]
                        z_ref = (z_cur - zeta_pde * grad_z).detach()
                    # recompute final x after z refinement
                    if labels is None:
                        x = G(z_ref, sigma_in, None, augment_labels=aug)
                    else:
                        x = G(z_ref, sigma_in, labels, augment_labels=aug)

            # ---- optional extra PDE-only refinement (shared "co_step") ----
            if co_step > 0 and zeta_pde > 0.0:
                for _ in range(co_step):
                    with torch.enable_grad():
                        x_cur = x.detach().clone().requires_grad_(True)
                        residual_map = rf(x_cur)
                        L_pde = _pde_loss_from_residual_map(residual_map)
                        grad_x = torch.autograd.grad(L_pde, x_cur, retain_graph=False, create_graph=False)[0]
                    x = (x_cur - zeta_pde * grad_x).detach()

        # ============================================================
        # (B) EDM multi-step sampling
        # ============================================================
        else:
            num_steps = int(args.num_steps)
            if num_steps < 2:
                raise ValueError("EDM sampling needs --num_steps >= 2. If you want one-step, set --one_step 1.")

            step_indices = torch.arange(num_steps, dtype=torch.float32, device=device)
            rho = float(args.rho)
            sigma_min = float(args.sigma_min)
            sigma_max = float(args.init_sigma)

            sigma_t_steps = (sigma_max ** (1 / rho) + step_indices / (num_steps - 1) *
                             (sigma_min ** (1 / rho) - sigma_max ** (1 / rho))) ** rho
            sigma_t_steps = torch.cat([torch.as_tensor(sigma_t_steps), torch.zeros_like(sigma_t_steps[:1])])  # last = 0

            x_next = torch.randn(cur_bs, C, H, W, dtype=torch.float32, device=device) * sigma_t_steps[0]

            pde_start_step = int(float(args.pde_ratio) * num_steps)

            for i, (sigma_t_cur, sigma_t_next) in tqdm.tqdm(
                list(enumerate(zip(sigma_t_steps[:-1], sigma_t_steps[1:]))),
                unit='step'
            ):
                with torch.enable_grad():
                    x_cur = x_next.detach().clone()
                    x_cur.requires_grad_(True)

                    sigma_t = torch.as_tensor(sigma_t_cur, device=device)
                    sigma_t_next = torch.as_tensor(sigma_t_next, device=device)

                    # Predictor
                    x_N = G(x_cur, sigma_t, class_labels=labels).to(torch.float32)
                    d_cur = (x_cur - x_N) / sigma_t
                    x_next = x_cur + (sigma_t_next - sigma_t) * d_cur

                    # Corrector
                    if i < num_steps - 1:
                        x_N_next = G(x_next, sigma_t_next, class_labels=labels).to(torch.float32)
                        d_prime = (x_next - x_N_next) / sigma_t_next
                        x_next = x_cur + (sigma_t_next - sigma_t) * (0.5 * d_cur + 0.5 * d_prime)
                        x_N_for_pde = x_N_next
                    else:
                        x_N_for_pde = x_N

                    # PDE guidance (on last portion)
                    if (zeta_pde > 0.0) and (i >= pde_start_step):
                        residual_map = rf(x_N_for_pde)
                        L_pde = _pde_loss_from_residual_map(residual_map)

                        grad_x_cur_pde = torch.autograd.grad(
                            outputs=L_pde,
                            inputs=x_cur,
                            retain_graph=False,
                            create_graph=False
                        )[0]
                        x_next = x_next - zeta_pde * grad_x_cur_pde

            # CoCoGen PDE-only refinement
            if co_step > 0 and zeta_pde > 0.0:
                for _ in range(co_step):
                    with torch.enable_grad():
                        x_cur = x_next.detach().clone().requires_grad_(True)
                        residual_map = rf(x_cur)
                        L_pde = _pde_loss_from_residual_map(residual_map)
                        grad_x_pde = torch.autograd.grad(L_pde, x_cur, retain_graph=False, create_graph=False)[0]
                    x_next = (x_cur - zeta_pde * grad_x_pde).detach()

            x = x_next

        # ============================================================
        # Metrics / save panel
        # ============================================================
        generated_samples_list.append(x.detach().cpu())

        residual = rf(x)
        per_l1, per_l2 = reduce_residual_stats(residual)
        l1_list.append(per_l1.mean().item())
        l2_list.append(per_l2.mean().item())

        if args.save_panel and it == 0 and HAS_PLT:
            try:
                x_final = postprocess_fn(x)
                panel(x_final, residual, args.save_panel, max_rows=min(4, cur_bs))
                print(f'[panel] saved -> {args.save_panel}')
            except Exception as e:
                print(f'[panel] skip ({e})')

    mean_l1 = float(np.mean(l1_list)) if l1_list else float('nan')
    mean_l2 = float(np.mean(l2_list)) if l2_list else float('nan')
    dt = time.time() - t0

    all_generated = torch.cat(generated_samples_list, dim=0)
    _save_mat_if_needed(args, all_generated)

    out = {
        'pkl': args.pkl,
        'pde': args.pde,
        'one_step': int(args.one_step),
        'init_sigma': float(args.init_sigma),
        'num_steps': int(args.num_steps) if args.one_step == 0 else 1,
        'rho': float(args.rho),
        'sigma_min': float(args.sigma_min),
        'zeta_pde': float(args.zeta_pde),
        'pde_ratio': float(args.pde_ratio),
        'one_step_pde_steps': int(args.one_step_pde_steps),
        'co_step': int(args.co_step),
        'samples': int(args.samples),
        'batch': int(args.batch),
        'mean_residual_l1': mean_l1,
        'mean_residual_l2': mean_l2,
        'sec_total': dt,
        'sec_per_sample': dt / max(1, args.samples),
    }
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
