# deps: numpy scipy h5py
# conda install -c conda-forge numpy scipy h5py

import os
import h5py
import numpy as np
from numpy.fft import irfftn
import scipy
from scipy.sparse import coo_matrix, spdiags
from scipy.sparse.linalg import spsolve, cg
import argparse
from tqdm import tqdm

# -----------------------------
# Gaussian Random Fields (two flavors)
# -----------------------------
def sample_grf_powerlaw(alpha: float, tau: float, S: int, rng: np.random.Generator) -> np.ndarray:
    """
    Zero-mean GRF on SxS with power spectrum ~(k^2 + tau^2)^(-alpha/2).
    Returns float32 array (S, S) with unit std.
    """
    kx = np.fft.fftfreq(S) * (2 * np.pi)
    ky = np.fft.rfftfreq(S) * (2 * np.pi)
    KX, KY = np.meshgrid(kx, ky, indexing="ij")
    k2 = KX**2 + KY**2

    ps = (k2 + tau**2) ** (-alpha / 2.0)
    ps[0, 0] = 0.0  # remove DC (optional)

    noise = rng.normal(size=(S, ky.size)) + 1j * rng.normal(size=(S, ky.size))
    field_hat = noise * np.sqrt(ps)

    g = irfftn(field_hat, s=(S, S), axes=(0, 1)).astype(np.float32)
    g /= (g.std() + 1e-8)
    return g


def sample_grf_gaussian(ell: float, S: int, rng: np.random.Generator) -> np.ndarray:
    """
    Zero-mean GRF with Gaussian covariance; 'ell' ~ correlation length in pixels.
    Returns float32 (S,S) with unit std.
    """
    kx = np.fft.fftfreq(S) * (2 * np.pi)
    ky = np.fft.rfftfreq(S) * (2 * np.pi)
    KX, KY = np.meshgrid(kx, ky, indexing="ij")
    k2 = KX**2 + KY**2

    filt = np.exp(-0.5 * (ell**2) * k2)
    noise = rng.normal(size=(S, ky.size)) + 1j * rng.normal(size=(S, ky.size))
    g = irfftn(noise * filt, s=(S, S), axes=(0, 1)).astype(np.float32)
    g /= (g.std() + 1e-8)
    return g


# -----------------------------
# Assemble L for -div(a grad u) = f with Dirichlet u=0
# Harmonic means on edges; M-matrix: diag>0, off-diag<=0; include 1/h^2 scaling.
# -----------------------------
def build_operator_div_a_grad(a: np.ndarray):
    S = a.shape[0]
    N = S * S
    idx = lambda i, j: i * S + j

    # grid spacing on [0,1]^2
    h = 1.0 / (S - 1)
    scale = 1.0 / (h * h)

    eps = 1e-12

    def hmean(x, y):
        return 2.0 / (1.0 / np.maximum(x, eps) + 1.0 / np.maximum(y, eps))

    a_e = hmean(a[:-1, :], a[1:, :])  # (S-1,S) edge between i-1 and i
    a_n = hmean(a[:, :-1], a[:, 1:])  # (S,S-1) edge between j-1 and j

    rows, cols, data = [], [], []
    for i in range(S):
        for j in range(S):
            r = idx(i, j)

            # Dirichlet boundary row: identity
            if i == 0 or i == S - 1 or j == 0 or j == S - 1:
                rows.append(r)
                cols.append(r)
                data.append(1.0)
                continue

            diag = 0.0

            # left neighbor (through edge between i-1 and i)
            w = a_e[i - 1, j] * scale
            rows.append(r)
            cols.append(idx(i - 1, j))
            data.append(-w)
            diag += w

            # right neighbor (through edge between i and i+1)
            w = a_e[i, j] * scale
            rows.append(r)
            cols.append(idx(i + 1, j))
            data.append(-w)
            diag += w

            # down neighbor (through edge between j-1 and j)
            w = a_n[i, j - 1] * scale
            rows.append(r)
            cols.append(idx(i, j - 1))
            data.append(-w)
            diag += w

            # up neighbor (through edge between j and j+1)
            w = a_n[i, j] * scale
            rows.append(r)
            cols.append(idx(i, j + 1))
            data.append(-w)
            diag += w

            # center
            rows.append(r)
            cols.append(r)
            data.append(diag)

    L = coo_matrix(
        (np.array(data, dtype=np.float64), (np.array(rows), np.array(cols))),
        shape=(N, N),
    ).tocsr()
    return L


def solve_gwf(a: np.ndarray, f: np.ndarray, solver: str = "spsolve") -> np.ndarray:
    """
    Solve -div(a grad u) = f, Dirichlet u=0 on boundary.
    Returns u with shape (S, S), float32.

    solver: "spsolve" (default) or "cg"
    """
    S = a.shape[0]
    L = build_operator_div_a_grad(a)
    b = f.astype(np.float64).reshape(-1)

    # Dirichlet RHS = 0 on boundary nodes (consistent with identity rows)
    boundary = np.zeros((S, S), dtype=bool)
    boundary[0, :] = boundary[-1, :] = True
    boundary[:, 0] = boundary[:, -1] = True
    b[boundary.reshape(-1)] = 0.0

    if solver == "cg":
        # simple Jacobi preconditioner
        M = spdiags(1.0 / L.diagonal(), 0, L.shape[0], L.shape[1])
        u_vec, info = cg(L, b, M=M, atol=0, rtol=1e-10, maxiter=2000)
        if info != 0:
            # fall back if CG didn't converge
            u_vec = spsolve(L, b)
    else:
        u_vec = spsolve(L, b)

    return u_vec.astype(np.float32).reshape(S, S)


# -----------------------------
# Main generator (reproducible, chunked & compressed HDF5)
# -----------------------------
def generate_dataset(
    N=10000,
    S=128,
    reps=7,
    chunk=512,
    # field options — choose ONE of the samplers below
    use_gaussian=False,  # False: powerlaw(alpha,tau); True: gaussian(ell)
    alpha=3.5,
    tau=0.4,  # for powerlaw sampler
    ell=5.0,  # for gaussian sampler (pixels)
    sigma=0.5,  # scales lognormal contrast; ~0.3–0.7 is comfy
    out_dir="",
    base_seed=12345,
    compress=True,
    solver="spsolve",  # "spsolve" or "cg"
):
    """
    Writes 'reps' HDF5 files with datasets:
      lognorm_a_data, thresh_a_data, lognorm_p_data, thresh_p_data
    Each has shape (N, S, S), dtype float32.
    Reproducible: RNG is seeded as base_seed + rep.
    """
    os.makedirs(out_dir, exist_ok=True)

    for rep in tqdm(range(1, reps + 1), desc="Generating HDF5 files", unit="file"):
        rng = np.random.default_rng(base_seed + rep)
        path = os.path.join(out_dir, f"{N}-{S}-{S}_{rep}.h5")
        with h5py.File(path, "w") as h5:
            ds_kwargs = dict(chunks=(min(chunk, N), S, S), dtype="f4")
            if compress:
                ds_kwargs.update(dict(compression="gzip", compression_opts=4, shuffle=True))

            d_loga = h5.create_dataset("lognorm_a_data", (N, S, S), **ds_kwargs)
            d_thra = h5.create_dataset("thresh_a_data", (N, S, S), **ds_kwargs)
            d_logp = h5.create_dataset("lognorm_p_data", (N, S, S), **ds_kwargs)
            d_thrp = h5.create_dataset("thresh_p_data", (N, S, S), **ds_kwargs)

            f = np.ones((S, S), dtype=np.float32)

            for j1 in tqdm(range(0, N, chunk), desc=f"Rep {rep}/{reps} - Chunks", unit="chunk", leave=False):
                j2 = min(N, j1 + chunk)
                n_this = j2 - j1

                la_batch = np.empty((n_this, S, S), np.float32)
                ta_batch = np.empty((n_this, S, S), np.float32)
                lp_batch = np.empty((n_this, S, S), np.float32)
                tp_batch = np.empty((n_this, S, S), np.float32)

                for i in tqdm(range(n_this), desc=f"  Samples", unit="sample", leave=False):
                    if use_gaussian:
                        g = sample_grf_gaussian(ell=ell, S=S, rng=rng)
                    else:
                        g = sample_grf_powerlaw(alpha=alpha, tau=tau, S=S, rng=rng)

                    # lognormal coefficient: a = exp(sigma * g)
                    la = np.exp(sigma * g).astype(np.float32)
                    # NOTE: no geometric-mean normalization (preserves sigma semantics)

                    # thresholded coefficient in {3,12}
                    ta = (3.0 + 9.0 * (g >= 0)).astype(np.float32)

                    lp = solve_gwf(la, f, solver=solver)
                    tp = solve_gwf(ta, f, solver=solver)

                    la_batch[i] = la
                    ta_batch[i] = ta
                    lp_batch[i] = lp
                    tp_batch[i] = tp

                d_loga[j1:j2] = la_batch
                d_thra[j1:j2] = ta_batch
                d_logp[j1:j2] = lp_batch
                d_thrp[j1:j2] = tp_batch

        print(f"[rep {rep}/{reps}] saved -> {path}")


# -----------------------------
# Residual (interior-only, grid-consistent)
# -----------------------------
def residual_norm(a, u, fval=1.0):
    """
    Relative L2 residual over interior equations only, with h^2 weighting:
      ||L u - f||_h / ||f||_h
    """
    S = a.shape[0]
    h = 1.0 / (S - 1)
    L = build_operator_div_a_grad(a)

    uvec = u.reshape(-1).astype(np.float64)
    r_full = L @ uvec

    f = np.full(S * S, float(fval), dtype=np.float64)

    boundary = np.zeros((S, S), dtype=bool)
    boundary[0, :] = boundary[-1, :] = True
    boundary[:, 0] = boundary[:, -1] = True
    mask = ~boundary.reshape(-1)

    r = (r_full - f)[mask]
    f_int = f[mask]

    num = np.sqrt(h * h * np.dot(r, r))
    den = np.sqrt(h * h * np.dot(f_int, f_int)) + 1e-12
    return float(num / den)


# -----------------------------
# Tiny self-check: residual on a few samples (optional)
# -----------------------------
def quick_self_check(path, kind="thresh", k_list=(0, 1, 2)):
    with h5py.File(path, "r") as f:
        a_ds = f[f"{kind}_a_data"]
        u_ds = f[f"{kind}_p_data"]
        vals = []
        for k in k_list:
            a = a_ds[k][...]
            u = u_ds[k][...]
            rn = residual_norm(a, u)
            vals.append(rn)
            print(f"{os.path.basename(path)} [{kind}] sample {k}: interior rel L2 residual = {rn:.2e}")
        if len(vals) >= 2:
            print(f"median residual: {np.median(vals):.2e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate Darcy Flow dataset with random coefficient fields."
    )
    
    # Required argument
    parser.add_argument(
        "--out_dir",
        type=str,
        required=True,
        help="Output directory where HDF5 files will be saved (required)."
    )
    
    # Data generation parameters
    parser.add_argument(
        "--N",
        type=int,
        default=10000,
        help="Number of samples per HDF5 file (default: 10000)."
    )
    parser.add_argument(
        "--S",
        type=int,
        default=32,
        help="Spatial resolution (S x S grid, default: 32)."
    )
    parser.add_argument(
        "--reps",
        type=int,
        default=7,
        help="Number of HDF5 files to generate (default: 7)."
    )
    parser.add_argument(
        "--chunk",
        type=int,
        default=512,
        help="Chunk size for HDF5 datasets (default: 512)."
    )
    
    # Field generation options
    parser.add_argument(
        "--use_gaussian",
        action="store_true",
        default=True,
        help="Use Gaussian random field sampler (default: True)."
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=3.5,
        help="Power-law exponent (only for power-law sampler, default: 3.5)."
    )
    parser.add_argument(
        "--tau",
        type=float,
        default=0.4,
        help="Power-law frequency cutoff (only for power-law sampler, default: 0.4)."
    )
    parser.add_argument(
        "--ell",
        type=float,
        default=3.5,
        help="Correlation length in pixels (only for Gaussian sampler, default: 3.5)."
    )
    parser.add_argument(
        "--sigma",
        type=float,
        default=0.5,
        help="Lognormal contrast scaling factor (default: 0.5, range 0.3-0.7)."
    )
    
    # Solver and compression options
    parser.add_argument(
        "--base_seed",
        type=int,
        default=12345,
        help="Base random seed for reproducibility (default: 12345)."
    )
    parser.add_argument(
        "--compress",
        action="store_true",
        dest="compress",
        default=True,
        help="Enable gzip compression for HDF5 (default: True)."
    )
    parser.add_argument(
        "--no_compress",
        action="store_false",
        dest="compress",
        help="Disable gzip compression for HDF5."
    )
    parser.add_argument(
        "--solver",
        type=str,
        choices=["spsolve", "cg"],
        default="cg",
        help="Linear solver for PDE: 'spsolve' (LU) or 'cg' (conjugate gradient, default: cg)."
    )
    
    args = parser.parse_args()
    
    # Call generate_dataset with parsed arguments
    generate_dataset(
        N=args.N,
        S=args.S,
        reps=args.reps,
        chunk=args.chunk,
        use_gaussian=args.use_gaussian,
        alpha=args.alpha,
        tau=args.tau,
        ell=args.ell,
        sigma=args.sigma,
        out_dir=args.out_dir,
        base_seed=args.base_seed,
        compress=args.compress,
        solver=args.solver,
    )