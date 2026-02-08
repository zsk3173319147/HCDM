import random
from typing import Optional, Callable
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch_scatter import scatter_add
import numpy as np
import torch_scatter
from torch_scatter import scatter_mean, scatter_max

from .layer import HyperEncoder
from .mlp_hgnn import  Denoising_Unet
from model import utils
from .loss import reconstruction_loss, struct_loss


class TimeEmbedding(nn.Module):
    def __init__(self, T, d_model, dim):
        super().__init__()
        emb = torch.arange(0, d_model, step=2) / d_model * np.log(10000)
        emb = torch.exp(-emb)
        pos = torch.arange(T).float()
        emb = pos[:, None] * emb[None, :]
        emb = torch.stack([torch.sin(emb), torch.cos(emb)], dim=-1)
        emb = emb.view(T, d_model)

        self.time_embed = nn.Sequential(
            nn.Embedding.from_pretrained(emb, freeze=False),
            nn.Linear(d_model, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )
    
    def forward(self, t):
        return self.time_embed(t)
    
def get_beta_schedule(beta_schedule, beta_start, beta_end, num_diffusion_timesteps):
    def sigmoid(x):
        return 1 / (np.exp(-x) + 1)
    
    if beta_schedule == "cosine":
        s = 0.008
        steps = num_diffusion_timesteps + 1
        x = torch.linspace(0, num_diffusion_timesteps, steps, dtype=torch.float64)
        alphas_cumprod = torch.cos(((x / num_diffusion_timesteps) + s) / (1 + s) * torch.pi * 0.5) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        betas = torch.clip(betas, 0.0001, 0.9999)
        return betas.float()

    if beta_schedule == "quad":
        betas = (
            np.linspace(
                beta_start ** 0.5,
                beta_end ** 0.5,
                num_diffusion_timesteps,
                dtype=np.float64,
            )
            ** 2
        )
    elif beta_schedule == "linear":
        betas = np.linspace(
            beta_start, beta_end, num_diffusion_timesteps, dtype=np.float64
        )
    elif beta_schedule == "const":
        betas = beta_end * np.ones(num_diffusion_timesteps, dtype=np.float64)
    elif beta_schedule == "jsd":  # 1/T, 1/(T-1), 1/(T-2), ..., 1
        betas = 1.0 / np.linspace(
            num_diffusion_timesteps, 1, num_diffusion_timesteps, dtype=np.float64
        )
    elif beta_schedule == "sigmoid":
        betas = np.linspace(-6, 6, num_diffusion_timesteps)
        betas = sigmoid(betas) * (beta_end - beta_start) + beta_start
    else:
        raise NotImplementedError(beta_schedule)
    assert betas.shape == (num_diffusion_timesteps,)
    return torch.from_numpy(betas).float()

class LatentDiffusion(nn.Module):
    def __init__(
            self,
            encoder_in_dim: int,
            latent_dim: int, 
            encoder_layers: int,
            loss_weight: int,

            denoiser_hidden_dim: int,
            denoiser_layers: int,
            denoiser_dropout: float,

            beta_schedule: str = 'linear',
            beta_start: float = 0.0001,
            beta_end: float = 0.05,
            T: int = 1000,
            
            activation: str = 'prelu',
            norm: str = 'layernorm',
            cached_conv: bool = False,
            row_norm_conv: bool = True
         ):
        super(LatentDiffusion, self).__init__()
        self.T = T
        self.beta_schedule=beta_schedule
        self.latent_dim = latent_dim
        self.loss_weight=loss_weight

        self.encoder = HyperEncoder(
            in_dim=encoder_in_dim,
            node_dim=latent_dim,
            num_layers=encoder_layers,
            act=utils.create_activation('relu'),
            cached=cached_conv,
            row_norm=row_norm_conv
        )

        self.denoiser = Denoising_Unet(
            in_dim=latent_dim,
            num_hidden=denoiser_hidden_dim,
            out_dim=latent_dim,
            num_layers=denoiser_layers,
            dropout=denoiser_dropout,
            activation=activation,
            norm=norm,
            cached=cached_conv,
            row_norm=row_norm_conv
        )

        self.time_embedding = TimeEmbedding(T, denoiser_hidden_dim, denoiser_hidden_dim)
        self.struct_loss_proj = nn.Linear(latent_dim, latent_dim)
        betas = get_beta_schedule(beta_schedule, beta_start, beta_end, T)
        alphas = 1. - betas
        alphas_bar = torch.cumprod(alphas, dim=0)
        
        self.register_buffer('betas', betas)
        self.register_buffer('sqrt_alphas_bar', torch.sqrt(alphas_bar))
        self.register_buffer('sqrt_one_minus_alphas_bar', torch.sqrt(1. - alphas_bar))

    def get_time_embedding(self, t):
        return self.time_embedding(t)

    def forward_diffusion(self, z_0, t):
        # t: [N] long tensor
        sqrt_alphas_bar_t = self.sqrt_alphas_bar[t].view(-1, 1)
        sqrt_one_minus_alphas_bar_t = self.sqrt_one_minus_alphas_bar[t].view(-1, 1)

        # Standard isotropic Gaussian noise
        noise = torch.randn_like(z_0)

        # DDPM-style forward diffusion in latent space
        z_t = sqrt_alphas_bar_t * z_0 + sqrt_one_minus_alphas_bar_t * noise
        return z_t, noise
    
    def forward(self, data):

        z_0, e_0 = self.encoder(data.x, data.hyperedge_index, data.num_nodes, data.num_edges)
        e_0_proj = self.struct_loss_proj(e_0)

        t_scalar = torch.randint(0, self.T, (1,), device=z_0.device)
        t_for_diffusion = t_scalar.expand(z_0.shape[0])
        z_t, noise = self.forward_diffusion(z_0, t_for_diffusion)
        
        time_embed = self.get_time_embedding(t_for_diffusion)
        
        predicted_z0, _ = self.denoiser(
            z_t, data.hyperedge_index, time_embed, data.num_nodes, data.num_edges
        )
        
        loss = struct_loss(z_0,e_0_proj,data.hyperedge_index) + self.loss_weight * reconstruction_loss(predicted_z0, z_0)
        loss_item = {"loss": loss.item()}
        return loss, loss_item

    @torch.no_grad()
    def embed(self, data, T_list):

        self.eval() 
        z_0, _ = self.encoder(data.x, data.hyperedge_index, data.num_nodes, data.num_edges)
        all_representations = []
        
        for t_int in T_list:
            t = torch.full((z_0.shape[0],), t_int, device=z_0.device)
            z_t, _ = self.forward_diffusion(z_0, t)
            time_embed = self.get_time_embedding(t)
            _, representation = self.denoiser(
                z_t, data.hyperedge_index, time_embed, data.num_nodes, data.num_edges
            )
            all_representations.append(representation)
        final_representation = torch.cat(all_representations, dim=-1)
        
        return final_representation