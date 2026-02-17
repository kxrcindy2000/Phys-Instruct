# Copyright (c) 2022, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is licensed under a Creative Commons
# Attribution-NonCommercial-ShareAlike 4.0 International License.
# You should have received a copy of the license along with this
# work. If not, see http://creativecommons.org/licenses/by-nc-sa/4.0/

"""Loss functions used in the paper
"Elucidating the Design Space of Diffusion-Based Generative Models"."""

import torch
from torch_utils import persistence
from guidance.pde import DarcyResidual, BurgersResidual, HelmholtzResidual, PoissonResidual, NSNonboundedResidual
from functools import partial
#----------------------------------------------------------------------------
def _build_pde_guidance(pde_name, device):
    """
    Build PDE residual module and postprocessing function using configuration mapping.
    
    Args:
        pde_name: Name of PDE ('darcy', 'burgers', 'helmholtz', 'poisson', 'ns')
        device: torch device
    
    Returns:
        Tuple of (pde_fn, pf, postprocess_fn, vmax_norm)
    """
    if pde_name is None:
        return None, None, None, None
    # Configuration registry for all supported PDEs
    pde_registry = {
        'darcy': {
            'class': DarcyResidual,
            'init_kwargs': {'postprocess_input': True, 'discretize_a': False, 'domain_length': 1, 'pixels_per_dim': 32, 'device': device},
            'pde_kwargs': {'postprocess_input': True, 'discretize_a': True, 'domain_length': 1, 'pixels_per_dim': 32, 'device': device},
            'postprocess_method': '_postprocess',
            'vmax_norm': 1e2,
        },
        'burgers': {
            'class': BurgersResidual,
            'init_kwargs': {'postprocess_input': True, 'domain_length': 1, 'pixels_per_dim': 128, 'device': device},
            'pde_kwargs': {'postprocess_input': True, 'domain_length': 1, 'pixels_per_dim': 128, 'device': device},
            'postprocess_method': 'postprocess_burgers',
            'vmax_norm': 1e2,
        },
        'helmholtz': {
            'class': HelmholtzResidual,
            'init_kwargs': {'postprocess_input': True, 'domain_length': 1, 'pixels_per_dim': 128, 'k': 1, 'device': device},
            'pde_kwargs': {'postprocess_input': True, 'domain_length': 1, 'pixels_per_dim': 128, 'k': 1, 'device': device},
            'postprocess_method': 'postprocess_helmholtz',
            'vmax_norm': 1e2,
        },
        'poisson': {
            'class': PoissonResidual,
            'init_kwargs': {'postprocess_input': True, 'domain_length': 1, 'pixels_per_dim': 32, 'device': device},
            'pde_kwargs': {'postprocess_input': True, 'domain_length': 1, 'pixels_per_dim': 32, 'device': device},
            'postprocess_method': 'postprocess_poisson',
            'vmax_norm': 1e2,
        },
        'ns': {
            'class': NSNonboundedResidual,
            'init_kwargs': {'postprocess_input': True, 'domain_length': 1, 'pixels_per_dim': 64, 'device': device},
            'pde_kwargs': {'postprocess_input': True, 'domain_length': 1, 'pixels_per_dim': 64, 'device': device},
            'postprocess_method': 'postprocess_poisson',
            'vmax_norm': 1e2,
        },
    }
    
    if pde_name not in pde_registry:
        available = ', '.join(pde_registry.keys())
        raise ValueError(f"Invalid PDE '{pde_name}'. Available: {available}")
    
    config = pde_registry[pde_name]
    pde_class = config['class']
    
    # Instantiate PDE modules
    pde_fn = pde_class(**config['pde_kwargs'])
    pf = pde_class(**config['init_kwargs'])
    
    # Extract postprocess function
    method_name = config['postprocess_method']
    if method_name == '_postprocess':
        postprocess_fn = partial(pde_fn._postprocess)
    else:
        postprocess_fn = getattr(pf, method_name)
    
    vmax_norm = config.get('vmax_norm', 1e2)
    return pde_fn, pf, postprocess_fn, vmax_norm

#----------------------------------------------------------------------------
# Loss function corresponding to the variance preserving (VP) formulation
# from the paper "Score-Based Generative Modeling through Stochastic
# Differential Equations".

@persistence.persistent_class
class VPLoss:
    def __init__(self, beta_d=19.9, beta_min=0.1, epsilon_t=1e-5):
        self.beta_d = beta_d
        self.beta_min = beta_min
        self.epsilon_t = epsilon_t

    def __call__(self, net, images, labels, augment_pipe=None):
        rnd_uniform = torch.rand([images.shape[0], 1, 1, 1], device=images.device)
        sigma = self.sigma(1 + rnd_uniform * (self.epsilon_t - 1))
        weight = 1 / sigma ** 2
        y, augment_labels = augment_pipe(images) if augment_pipe is not None else (images, None)
        n = torch.randn_like(y) * sigma
        D_yn = net(y + n, sigma, labels, augment_labels=augment_labels)
        loss = weight * ((D_yn - y) ** 2)
        return loss

    def sigma(self, t):
        t = torch.as_tensor(t)
        return ((0.5 * self.beta_d * (t ** 2) + self.beta_min * t).exp() - 1).sqrt()

#----------------------------------------------------------------------------
# Loss function corresponding to the variance exploding (VE) formulation
# from the paper "Score-Based Generative Modeling through Stochastic
# Differential Equations".

@persistence.persistent_class
class VELoss:
    def __init__(self, sigma_min=0.02, sigma_max=100):
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max

    def __call__(self, net, images, labels, augment_pipe=None):
        rnd_uniform = torch.rand([images.shape[0], 1, 1, 1], device=images.device)
        sigma = self.sigma_min * ((self.sigma_max / self.sigma_min) ** rnd_uniform)
        weight = 1 / sigma ** 2
        y, augment_labels = augment_pipe(images) if augment_pipe is not None else (images, None)
        n = torch.randn_like(y) * sigma
        D_yn = net(y + n, sigma, labels, augment_labels=augment_labels)
        loss = weight * ((D_yn - y) ** 2)
        return loss

#----------------------------------------------------------------------------
# Improved loss function proposed in the paper "Elucidating the Design Space
# of Diffusion-Based Generative Models" (EDM).

@persistence.persistent_class
class EDMLoss:
    def __init__(self, P_mean=-1.2, P_std=1.2, sigma_data=0.5):
        self.P_mean = P_mean
        self.P_std = P_std
        self.sigma_data = sigma_data

    def __call__(self, net, images, labels=None, augment_pipe=None):
        rnd_normal = torch.randn([images.shape[0], 1, 1, 1], device=images.device)
        sigma = (rnd_normal * self.P_std + self.P_mean).exp()
        weight = (sigma ** 2 + self.sigma_data ** 2) / (sigma * self.sigma_data) ** 2
        y, augment_labels = augment_pipe(images) if augment_pipe is not None else (images, None)
        n = torch.randn_like(y) * sigma
        D_yn = net(y + n, sigma, labels, augment_labels=augment_labels)
        loss = weight * ((D_yn - y) ** 2)
        return loss

#----------------------------------------------------------------------------

#----------------------------------------------------------------------------
# loss function for physics-informed diffusion models (PIDM), which adds an optional PDE residual loss term to the standard EDM data loss.

@persistence.persistent_class
class PIDMLoss:
    def __init__(
        self,
        P_mean=-1.2,
        P_std=1.2,
        sigma_data=0.5,
        pde=None,
        pde_weight=0.0,
    ):
        """
        Args:
            P_mean, P_std, sigma_data: standard EDM hyperparameters.
            reward_fn_name: name of PDE residual ('darcy', 'burgers', etc.) or None.
            reward_weight: scalar weight multiplying the PDE residual loss term.
        """
        self.P_mean = P_mean
        self.P_std = P_std
        self.sigma_data = sigma_data

        self.pde = pde
        self.reward_weight = pde_weight
        self.rf = None  # built lazily on first use

    def _maybe_build_reward(self, device):
        if self.pde is not None and self.rf is None:
            self.rf, _, _, _ = _build_pde_guidance(self.pde, device)

    def __call__(self, net, images, labels=None, augment_pipe=None):
        # --- standard EDM data loss part ---
        rnd_normal = torch.randn([images.shape[0], 1, 1, 1], device=images.device)
        sigma = (rnd_normal * self.P_std + self.P_mean).exp()
        weight = (sigma ** 2 + self.sigma_data ** 2) / (sigma * self.sigma_data) ** 2  # shape (B,1,1,1)

        y, augment_labels = augment_pipe(images) if augment_pipe is not None else (images, None)
        n = torch.randn_like(y) * sigma
        D_yn = net(y + n, sigma, labels, augment_labels=augment_labels)

        # data loss: (B, C, H, W)
        data_loss = weight * ((D_yn - y) ** 2)

        # --- PDE residual loss part (optional) ---
        pde_loss = None
        if self.pde is not None and self.reward_weight != 0.0:
            self._maybe_build_reward(images.device)
            if self.rf is not None:
                # rf is assumed to take predicted field (e.g. [a, u]) in training space.
                residual = self.rf(D_yn)
                if isinstance(residual, (tuple, list)):
                    residual = residual[0]

                # mean squared residual per sample: shape (B,1,1,1)
                dims = list(range(1, residual.ndim))
                pde_loss = (residual ** 2).mean(dim=dims, keepdim=True)

                # weight across noise levels & scale by reward_weight
                pde_loss = weight * self.reward_weight * pde_loss  # (B,1,1,1)

        # If no PDE loss used, keep old API (single tensor)
        if pde_loss is None:
            return data_loss
        else:
            # Return separately: (data_loss, pde_loss)
            return data_loss, pde_loss
