import torch
import torch.nn as nn
import torch.nn.functional as F

from .layer import ProposedConv 
from .utils import create_activation, create_norm

class Residual(nn.Module):
    def __init__(self, fnc):
        super().__init__()
        self.fnc = fnc

    def forward(self, x, *args, **kwargs):
        return self.fnc(x, *args, **kwargs) + x


class MlpBlock(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int,
                 norm: str = 'layernorm', activation: str = 'prelu'):
        super(MlpBlock, self).__init__()
        self.in_proj = nn.Linear(in_dim, hidden_dim)
        self.res_mlp = Residual(nn.Sequential(nn.Linear(hidden_dim, hidden_dim),
                                              create_norm(norm)(hidden_dim),
                                              create_activation(activation),
                                              nn.Linear(hidden_dim, hidden_dim)))
        self.out_proj = nn.Linear(hidden_dim, out_dim)
        self.act = create_activation(activation)
    def forward(self, x):
        x = self.in_proj(x)
        x = self.res_mlp(x)
        x = self.out_proj(x)
        x = self.act(x)
        return x
    
class Denoising_Unet(nn.Module):
    def __init__(self,
                 in_dim: int,        
                 num_hidden: int,    
                 out_dim: int,       
                 num_layers: int,    
                 dropout: float = 0.3,
                 activation: str = 'prelu',
                 norm: str = 'layernorm',
                 cached: bool = False,
                 row_norm: bool = True
                 ):
        super(Denoising_Unet, self).__init__()
        
        self.num_layers = num_layers
        self.down_layers = nn.ModuleList()
        self.up_layers = nn.ModuleList()
        self.act = create_activation(activation)

        self.mlp_in_t = MlpBlock(in_dim, num_hidden * 2, num_hidden, norm=norm, activation=activation)
        self.mlp_middle = MlpBlock(num_hidden, num_hidden, num_hidden, norm=norm, activation=activation)
        self.mlp_out = MlpBlock(num_hidden, out_dim, out_dim, norm=norm, activation=activation)

        for _ in range(num_layers):
            self.down_layers.append(
                ProposedConv(
                    in_dim=num_hidden,
                    hid_dim=num_hidden,  
                    out_dim=num_hidden,
                    dropout=dropout,
                    act=self.act,
                    cached=cached,
                    row_norm=row_norm
                )
            )

            self.up_layers.append(
                ProposedConv(
                    in_dim=num_hidden, 
                    hid_dim=num_hidden,
                    out_dim=num_hidden,
                    dropout=dropout,
                    act=self.act,
                    cached=cached,
                    row_norm=row_norm
                )
            )

        self.up_layers = self.up_layers[::-1] 

    def forward(self, z_t, hyperedge_index, time_embed, num_nodes, num_edges):
 
        h_t = self.mlp_in_t(z_t)
        
        down_hidden = []
        for l in range(self.num_layers):

            h_t = h_t + time_embed
            h_t, _ = self.down_layers[l](h_t, hyperedge_index, num_nodes, num_edges)
            h_t = self.act(h_t)
            
            down_hidden.append(h_t)
            
        h_t = self.mlp_middle(h_t)

        out_hidden = []
        for l in range(self.num_layers):
            h_t = h_t + down_hidden[self.num_layers - l - 1]
            h_t = h_t + time_embed
            h_t, _ = self.up_layers[l](h_t, hyperedge_index, num_nodes, num_edges)
            h_t = self.act(h_t)
            out_hidden.append(h_t)
            
        predicted_z0 = self.mlp_out(h_t)
        representation = torch.cat(out_hidden, dim=-1)

        return predicted_z0, representation