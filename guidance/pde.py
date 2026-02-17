import torch
import torch.nn.functional as F
from torch import nn

'''Residual class structure modified from https://github.com/mingze-yuan/PIRF'''

class DarcyResidual(nn.Module):
    """
    Residual R = -div(a ∇u) - f  (with f ≡ 1), computed with:
      - harmonic means on faces
      - interior-only stencil (boundary residual = 0)
      - 1/h^2 scaling, h = 1/(S-1) if pixels_at_boundary=True else 1/S
    Expects x0_pred shape (B, 2, S, S): channel 0 = a, channel 1 = u.
    """
    def __init__(
        self,
        postprocess_input: bool = False,     # set True if x0_pred is in training-space and must be de-normalized
        discretize_a: bool = False,          # keep input coefs: default False (no binarization)
        domain_length: float = 1.0,
        pixels_per_dim: int = 32,
        pixels_at_boundary: bool = True,     # generator used h = 1/(S-1) on [0,1]^2 with boundary pixels
        u_scale: float = 75.0,               # if postprocessing, this should match your training transform
        device: str = 'cpu'
    ):
        super().__init__()
        self.postprocess_input = postprocess_input
        self.discretize_a = discretize_a     # recommended False per your request to “keep input coefs”
        self.S = int(pixels_per_dim)
        self.pixels_at_boundary = bool(pixels_at_boundary)
        self.u_scale = float(u_scale)

        # grid spacing
        if self.pixels_at_boundary:
            self.h = domain_length / (self.S - 1)
        else:
            self.h = domain_length / self.S
        self.register_buffer('f_rhs', torch.ones(1, 1, self.S, self.S, device=device, dtype=torch.float32))

    @staticmethod
    def _harmonic_mean(x, y, eps=1e-12):
        x = torch.clamp(x, min=eps)
        y = torch.clamp(y, min=eps)
        return 2.0 / (x.reciprocal() + y.reciprocal())

    def _postprocess(self, x: torch.Tensor) -> torch.Tensor:
        assert x.ndim == 4 and x.shape[1] == 2, f"Expected (B,2,S,S), got {tuple(x.shape)}"
        a_t, u_t = x[:, :1], x[:, 1:]
        a = (a_t + 1.5) / 0.2
        if self.discretize_a:
            a = torch.where(a > 7.5, torch.tensor(12.0, device=a.device, dtype=a.dtype),
                                   torch.tensor(3.0,  device=a.device, dtype=a.dtype))
        u = (u_t + 0.9) / self.u_scale
        return torch.cat([a, u], dim=1)

    def forward(self, x0_pred: torch.Tensor) -> torch.Tensor:
        """
        Returns residual map (B,1,S,S) with boundary entries = 0.
        """
        if self.postprocess_input:
            x = self._postprocess(x0_pred)
        else:
            x = x0_pred
        assert x.ndim == 4 and x.shape[1] == 2, f"Expected (B,2,S,S), got {tuple(x.shape)}"
        a, u = x[:, :1], x[:, 1:]

        B, _, S, _ = u.shape
        assert S == self.S, f"S mismatch: class S={self.S}, input S={S}"

        # face harmonic means (no padding; shapes noted at right)
        # east/west faces: (B,1,S-1,S)
        a_e = self._harmonic_mean(a[:, :, 0:S-1, :], a[:, :, 1:S, :])
        # north/south faces: (B,1,S,S-1)
        a_n = self._harmonic_mean(a[:, :, :, 0:S-1], a[:, :, :, 1:S])

        # interior indexers
        i, im1, ip1 = slice(1, S-1), slice(0, S-2), slice(2, S)
        j, jm1, jp1 = slice(1, S-1), slice(0, S-2), slice(2, S)

        # fluxes at faces around each interior node (i,j)
        Fe = a_e[:, :, i,  j]  * (u[:, :, ip1, j]  - u[:, :, i,  j])
        Fw = a_e[:, :, im1, j] * (u[:, :, i,  j]   - u[:, :, im1, j])
        Fn = a_n[:, :, i,  j]  * (u[:, :, i,  jp1] - u[:, :, i,  j])
        Fs = a_n[:, :, i,  jm1]* (u[:, :, i,  j]   - u[:, :, i,  jm1])

        # divergence and residual: R = -div(a∇u) - f
        hh = self.h * self.h
        div = (Fe - Fw + Fn - Fs) / hh

        residual = torch.zeros_like(u)                     # boundary residual = 0 (Dirichlet)
        residual[:, :, i, j] = -div - self.f_rhs[:, :, i, j]  # interior only, f ≡ 1

        return residual

    
class BurgersResidual(nn.Module):
    def __init__(self, postprocess_input: bool, domain_length=1.0, pixels_per_dim=128, device=torch.device('cuda')):
        super().__init__()
        self.postprocess_input = postprocess_input
        self.domain_length = domain_length
        self.pixels_per_dim = pixels_per_dim
        self.dx = domain_length / pixels_per_dim
        self.dt = domain_length / pixels_per_dim
        self.deriv_x = torch.tensor([[-1, 0, 1]], dtype=torch.float32, device=device).view(1, 1, 1, 3) / (2 * self.dx)
        self.deriv_t = torch.tensor([[-1], [0], [1]], dtype=torch.float32, device=device).view(1, 1, 3, 1) / (2 * self.dt)
        # calculate second derivative in the standard three point way
        self.second_x = torch.tensor([[1., -2., 1.]], dtype=torch.float32, device=device).view(1, 1, 1, 3) / (self.dx ** 2)

    @classmethod
    def postprocess_burgers(cls, x: torch.Tensor):
        assert x.shape[1] == 1 and x.ndim == 4
        return x * 1.415
    
    def forward(self, u: torch.Tensor):
        if self.postprocess_input:
            u = self.postprocess_burgers(u)
        deriv_x = self.deriv_x.to(u)
        deriv_t = self.deriv_t.to(u)
        second_x = self.second_x.to(u)
        u_x = F.pad(u, pad=(1, 1, 0, 0), mode='replicate')
        u_x = F.conv2d(u_x, deriv_x)
        u_t = F.conv2d(F.pad(u, pad=(0, 0, 1, 1), mode='replicate'), deriv_t) 
        u_xx = F.conv2d(F.pad(u, pad=(1, 1, 0, 0), mode='replicate'), second_x)
        
        pde_loss = u_t + u * u_x - 0.01 * u_xx
        return pde_loss

class HelmholtzResidual(nn.Module):
    def __init__(self, postprocess_input: bool, domain_length=1.0, pixels_per_dim=128, k=1, device=torch.device('cuda')):
        super().__init__()
        self.postprocess_input = postprocess_input
        self.domain_length = domain_length
        self.pixels_per_dim = pixels_per_dim
        self.dx = domain_length / (pixels_per_dim - 1)
        self.k = k
        self.device = device
        
    @classmethod
    def postprocess_helmholtz(cls, x: torch.Tensor):
        assert x.shape[1] == 2 and x.ndim == 4
        a, u = x.chunk(2, dim=1)
        a = a * 2.15
        u = u * 0.028
        return torch.cat([a, u], dim=1)
    

    def forward(self, x: torch.Tensor):
        if self.postprocess_input:
            x = self.postprocess_helmholtz(x)
        a, u = x.chunk(2, dim=1)
        B, C, S, _ = u.shape
        assert S == self.pixels_per_dim

        # Apply central difference only at interior 1:-1 positions (valid window)
        u_c  = u[:, :, 1:-1, 1:-1]
        d2u  = (u[:, :, 2:  , 1:-1] + u[:, :, 0:-2, 1:-1] +
                u[:, :, 1:-1, 2:  ] + u[:, :, 1:-1, 0:-2] - 4 * u_c) / (self.dx ** 2)

        # Create a zero residual map, write interior results into it; boundary is naturally 0
        residual = torch.zeros_like(u)
        residual[:, :, 1:-1, 1:-1] = d2u + self.k**2 * u_c - a[:, :, 1:-1, 1:-1]
        return residual
    
class PoissonResidual(nn.Module):
    def __init__(self, postprocess_input: bool, domain_length=1.0, pixels_per_dim=128, device=torch.device('cuda')):
        super().__init__()
        self.postprocess_input = postprocess_input
        self.domain_length = domain_length
        self.pixels_per_dim = pixels_per_dim
        self.dx = domain_length / (pixels_per_dim - 1)
        self.device = device
    
    @classmethod
    def postprocess_poisson(cls, x: torch.Tensor):
        assert x.shape[1] == 2 and x.ndim == 4
        a, u = x.chunk(2, dim=1)
        bf = -0.04141140524683362
        bu = 0.007536406382874783
        sf = 0.4228691484222392
        su = 32.6563870262887
        a = (a - bf) / (sf + 1e-12)
        u = (u - bu) / (su + 1e-12)
        return torch.cat([a, u], dim=1)
    
    def forward(self, x: torch.Tensor):
        """
        Calculates the PDE residual (Δu - a), zeroing boundaries,
        and maintaining the (B, 1, S, S) output shape.
        """
        if self.postprocess_input:
            x = self.postprocess_poisson(x)
        
        a, u = x.chunk(2, dim=1) # Both are (B, 1, S, S)
        
        u_padded = F.pad(u, (1, 1, 1, 1), 'constant', 0)
        
        d2u = (
            u_padded[:, :, :-2, 1:-1] +
            u_padded[:, :,  2:, 1:-1] +
            u_padded[:, :, 1:-1, :-2] +
            u_padded[:, :, 1:-1,  2:] -
            4 * u
        ) / (self.dx * self.dx)
        
        residual = d2u - a                 # Shape (B, 1, S, S)

        # Zero out boundaries
        residual[:, :, 0, :]  = 0
        residual[:, :, -1, :] = 0
        residual[:, :, :, 0]  = 0
        residual[:, :, :, -1] = 0
        
        # Return (B, 1, S, S) tensor
        return residual
        

class NSNonboundedResidual(nn.Module):
    """
    PDE residual module for NS-nonbounded dataset (aligned with teacher definition).

    Input:  x0_pred shape (B, 2, S, S), channel 0 = w0_scaled, channel 1 = wT_scaled
    Inverse scaling: w = (w_scaled - bias) / scale (consistent with scaler_ns_nonbounded.json)
    Residual: using the definition from teacher sampling script:
            residual = ∂_x wT + ∂_y wT (central difference, boundary set to 0)
    """

    def __init__(
        self,
        postprocess_input: bool = True,
        domain_length: float = 1.0,
        pixels_per_dim: int = 64,   
        device: torch.device = torch.device("cuda"),
    ):
        super().__init__()
        self.postprocess_input = postprocess_input
        self.domain_length = float(domain_length)
        self.pixels_per_dim = int(pixels_per_dim)

        # ---- Numbers extracted from scaler_ns_nonbounded.json ----
        bias_w0  = -0.009465785689669048
        scale_w0 =  0.6973711000293645
        bias_wT  =  0.009365121503710494
        scale_wT =  0.7104774464792594

        self.register_buffer("bias_w0",  torch.tensor(bias_w0,  dtype=torch.float32))
        self.register_buffer("scale_w0", torch.tensor(scale_w0, dtype=torch.float32))
        self.register_buffer("bias_wT",  torch.tensor(bias_wT,  dtype=torch.float32))
        self.register_buffer("scale_wT", torch.tensor(scale_wT, dtype=torch.float32))

    def _postprocess(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, 2, S, S) -> (w0, wT) at physical scale, still stacked together (B, 2, S, S)
        """
        assert x.ndim == 4 and x.shape[1] == 2, f"Expected (B,2,S,S), got {tuple(x.shape)}"
        w0_scaled, wT_scaled = x.chunk(2, dim=1)

        device, dtype = x.device, x.dtype
        b0 = self.bias_w0.to(device=device, dtype=dtype).view(1, 1, 1, 1)
        s0 = self.scale_w0.to(device=device, dtype=dtype).view(1, 1, 1, 1)
        bT = self.bias_wT.to(device=device, dtype=dtype).view(1, 1, 1, 1)
        sT = self.scale_wT.to(device=device, dtype=dtype).view(1, 1, 1, 1)

        #inv_scale: (x - bias) / scale
        w0 = (w0_scaled - b0) / (s0 + 1e-12)
        wT = (wT_scaled - bT) / (sT + 1e-12)

        return torch.cat([w0, wT], dim=1)

    def forward(self, x0_pred: torch.Tensor) -> torch.Tensor:
        """
        Returns residual (B, 1, S, S), defined as:
            residual = ∂_x wT + ∂_y wT (central difference, boundary set to 0)
        This is consistent with the definition of pde_loss in get_ns_nonbounded_loss in your teacher inference code.
        """
        if self.postprocess_input:
            x = self._postprocess(x0_pred)
        else:
            x = x0_pred

        assert x.ndim == 4 and x.shape[1] == 2, f"Expected (B,2,S,S), got {tuple(x.shape)}"
        _, wT = x.chunk(2, dim=1)  # wT: (B,1,S,S)

        B, _, S, _ = wT.shape
        assert S == self.pixels_per_dim, f"S mismatch: class S={self.pixels_per_dim}, input S={S}"

        # === first-order difference operator ===
        deriv_x = torch.tensor([[-1.0, 0.0, 1.0]], dtype=wT.dtype, device=wT.device).view(1, 1, 1, 3) / 2.0
        deriv_y = torch.tensor([[-1.0], [0.0], [1.0]], dtype=wT.dtype, device=wT.device).view(1, 1, 3, 1) / 2.0

        grad_x = F.conv2d(wT, deriv_x, padding=(0, 1))  # (B,1,S,S)
        grad_y = F.conv2d(wT, deriv_y, padding=(1, 0))  # (B,1,S,S)

        residual = grad_x + grad_y                       # (B,1,S,S)

        # Set boundary to 0
        residual[:, :, 0,  :] = 0
        residual[:, :, -1, :] = 0
        residual[:, :, :,  0] = 0
        residual[:, :, :, -1] = 0

        return residual
