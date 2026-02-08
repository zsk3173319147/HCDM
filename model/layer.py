import math
from typing import Optional, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.nn import Parameter
from torch_scatter import scatter,scatter_add

from torch_geometric.nn.conv import MessagePassing
from torch_geometric.nn.dense.linear import Linear
from torch_geometric.nn.inits import zeros


class ProposedConv(MessagePassing):
    _cached_norm_n2e: Optional[Tensor]
    _cached_norm_e2n: Optional[Tensor]

    def __init__(self, in_dim: int, hid_dim: int, out_dim: int, dropout: float = 0.0,
                 act: Callable = nn.PReLU(), bias: bool = True, cached: bool = False,
                 row_norm: bool = True, **kwargs):
        kwargs.setdefault('aggr', 'add')
        kwargs.setdefault('flow', 'source_to_target')
        super().__init__(node_dim=0, **kwargs)

        self.in_dim = in_dim
        self.hid_dim = hid_dim
        self.out_dim = out_dim
        self.dropout = dropout
        self.act = act
        self.cached = cached
        self.row_norm = row_norm

        self.lin_n2e = Linear(in_dim, hid_dim, bias=False, weight_initializer='glorot')
        self.lin_e2n = Linear(hid_dim, out_dim, bias=False, weight_initializer='glorot')

        if in_dim != out_dim:
            self.lin_skip = Linear(in_dim, out_dim, bias=False, weight_initializer='glorot')
        else:
            self.lin_skip = None

        # node gating (gamma_v in your paper)
        self.beta = Parameter(torch.Tensor(1))
        torch.nn.init.constant_(self.beta, 0.5)

        # NEW: hyperedge gating (gamma_e in your paper)
        self.gamma_e = Parameter(torch.Tensor(1))
        torch.nn.init.constant_(self.gamma_e, 0.5)

        if bias:
            self.bias_n2e = Parameter(torch.Tensor(hid_dim))
            self.bias_e2n = Parameter(torch.Tensor(out_dim))
        else:
            self.register_parameter('bias_n2e', None)
            self.register_parameter('bias_e2n', None)

        self.reset_parameters()

    def reset_parameters(self):
        self.lin_n2e.reset_parameters()
        self.lin_e2n.reset_parameters()
        if self.lin_skip is not None:
            self.lin_skip.reset_parameters()
        zeros(self.bias_n2e)
        zeros(self.bias_e2n)
        torch.nn.init.constant_(self.beta, 0.5)
        torch.nn.init.constant_(self.gamma_e, 0.5)
        self._cached_norm_n2e = None
        self._cached_norm_e2n = None

    def forward(self, x: Tensor, hyperedge_index: Tensor,
                num_nodes: Optional[int] = None, num_edges: Optional[int] = None,
                e_prev: Optional[Tensor] = None):
        """
        Returns:
          out: node embedding (N x out_dim)
          e:   hyperedge embedding (M x hid_dim)

        If e_prev is provided (M x hid_dim), hyperedge update uses residual gating:
          e_msg = De^{-1} H^T (x W_n2e) + b
          e_pre = (1-gamma_e) * e_msg + gamma_e * e_prev
          e     = act(e_pre); dropout(e)
        If e_prev is None, we keep original behavior: e = act(e_msg); dropout(e)
        """
        if num_nodes is None:
            num_nodes = x.shape[0]
        if num_edges is None and hyperedge_index.numel() > 0:
            num_edges = int(hyperedge_index[1].max()) + 1

        cache_norm_n2e = self._cached_norm_n2e
        cache_norm_e2n = self._cached_norm_e2n

        if (cache_norm_n2e is None) or (cache_norm_e2n is None):
            hyperedge_weight = x.new_ones(num_edges)
            node_idx, edge_idx = hyperedge_index
            Dn = scatter_add(hyperedge_weight[hyperedge_index[1]],
                             hyperedge_index[0], dim=0, dim_size=num_nodes)
            De = scatter_add(x.new_ones(hyperedge_index.shape[1]),
                             hyperedge_index[1], dim=0, dim_size=num_edges)

            if self.row_norm:
                Dn_inv = 1.0 / Dn
                Dn_inv[Dn_inv == float('inf')] = 0
                De_inv = 1.0 / De
                De_inv[De_inv == float('inf')] = 0
                norm_n2e = De_inv[edge_idx]
                norm_e2n = Dn_inv[node_idx]
            else:
                Dn_inv_sqrt = Dn.pow(-0.5)
                Dn_inv_sqrt[Dn_inv_sqrt == float('inf')] = 0
                De_inv_sqrt = De.pow(-0.5)
                De_inv_sqrt[De_inv_sqrt == float('inf')] = 0
                norm = De_inv_sqrt[edge_idx] * Dn_inv_sqrt[node_idx]
                norm_n2e = norm
                norm_e2n = norm

            if self.cached:
                self._cached_norm_n2e = norm_n2e
                self._cached_norm_e2n = norm_e2n
        else:
            norm_n2e = cache_norm_n2e
            norm_e2n = cache_norm_e2n

        x_in = x

        # -------------------------
        # Node -> Edge (message)
        # -------------------------
        x_msg = self.lin_n2e(x)
        e_msg = self.propagate(hyperedge_index, x=x_msg, norm=norm_n2e,
                               size=(num_nodes, num_edges))
        if self.bias_n2e is not None:
            e_msg = e_msg + self.bias_n2e

        # NEW: hyperedge residual gating if e_prev is given
        if e_prev is not None:
            # safety: ensure shape is [num_edges, hid_dim]
            if e_prev.size(0) != num_edges or e_prev.size(1) != self.hid_dim:
                raise ValueError(
                    f"e_prev shape must be [{num_edges}, {self.hid_dim}], "
                    f"got {list(e_prev.shape)}"
                )
            gamma_e = self.gamma_e.sigmoid()
            e_pre = (1.0 - gamma_e) * e_msg + gamma_e * e_prev
        else:
            e_pre = e_msg  # keep original behavior for denoiser etc.

        e = self.act(e_pre)
        e = F.dropout(e, p=self.dropout, training=self.training)

        # -------------------------
        # Edge -> Node
        # -------------------------
        x_e = self.lin_e2n(e)
        n = self.propagate(hyperedge_index.flip([0]), x=x_e, norm=norm_e2n,
                           size=(num_edges, num_nodes))
        if self.bias_e2n is not None:
            n = n + self.bias_e2n

        # skip connection for node
        if self.lin_skip is not None:
            x_self = self.lin_skip(x_in)
        else:
            x_self = x_in

        beta = self.beta.sigmoid()
        out = (1.0 - beta) * n + beta * x_self

        return out, e

    def message(self, x_j: Tensor, norm: Tensor):
        return norm.view(-1, 1) * x_j
    
class HyperEncoder(nn.Module):
    def __init__(self, in_dim, node_dim, num_layers=2, act: Callable = nn.PReLU(),
                 cached: bool = False, row_norm: bool = True):
        super(HyperEncoder, self).__init__()
        self.in_dim = in_dim
        self.node_dim = node_dim
        self.num_layers = num_layers
        self.act = act

        self.convs = nn.ModuleList()
        self.convs.append(
            ProposedConv(self.in_dim, self.node_dim, self.node_dim,
                         cached=cached, row_norm=row_norm, act=act)
        )
        for _ in range(num_layers - 1):
            self.convs.append(
                ProposedConv(self.node_dim, self.node_dim, self.node_dim,
                             cached=cached, row_norm=row_norm, act=act)
            )

        self.reset_parameters()

    def reset_parameters(self):
        for conv in self.convs:
            conv.reset_parameters()

    def forward(self, x: Tensor, hyperedge_index: Tensor, num_nodes: int, num_edges: int):
        x = F.layer_norm(x, (x.shape[-1],))

        e_prev = None
        for i in range(self.num_layers):
            x, e = self.convs[i](x, hyperedge_index, num_nodes, num_edges, e_prev=e_prev)
            x = self.act(x)
            e_prev = e  # carry hyperedge embedding to next layer

        return x, e

    
class UniGCNIIConv(MessagePassing):
    
    def __init__(self, in_features, out_features, **kwargs):
        super().__init__()
        kwargs.setdefault('aggr', 'add')
        kwargs.setdefault('flow', 'source_to_target')
        self.W = nn.Linear(in_features, out_features, bias=False)
        
    def forward(self, X, hyperedge_index, alpha, beta, X0, degV, degE, aug_weight = None, give_edge = False) :
        
        if give_edge : 
            
            num_nodes = X.shape[0]
            num_edges = int(hyperedge_index[1][-1]) + 1
            
            De = scatter_add(X.new_ones(hyperedge_index.shape[1]),
                             hyperedge_index[1], dim=0, dim_size=num_edges)
            
            De_inv = 1.0 / De
            De_inv[De_inv == float('inf')] = 0

            norm_n2e = De_inv[hyperedge_index[1]]
            
            N = X.shape[0]            
            Xe = self.propagate(hyperedge_index, x=X, norm=norm_n2e,
                               size=(num_nodes, num_edges))  # Node to edge: First pooling
            Xe = Xe * degE 
            Xv = self.propagate(hyperedge_index.flip([0]), x=Xe, norm=None,
                               size=(num_edges, num_nodes))  # Edge to node
            
            Xv = Xv * degV

            X = Xv 

            Xi = (1-alpha) * X + alpha * X0
            X = (1-beta) * Xi + beta * self.W(Xi)
            
            return X, Xe
            
        elif aug_weight is not None : 
            
            num_nodes = X.shape[0]
            num_edges = int(hyperedge_index[1][-1]) + 1
            
            De = scatter_add(X.new_ones(hyperedge_index.shape[1]),
                             hyperedge_index[1], dim=0, dim_size=num_edges)
            
            De_inv = 1.0 / De
            De_inv[De_inv == float('inf')] = 0

            norm_n2e = De_inv[hyperedge_index[1]]
            
            N = X.shape[0]            
            Xe = self.propagate(hyperedge_index, x=X, norm=norm_n2e,
                               size=(num_nodes, num_edges), aug_weight = aug_weight)  # Node to edge: First pooling
            Xe = Xe * degE 
            Xv = self.propagate(hyperedge_index.flip([0]), x=Xe, norm=None,
                               size=(num_edges, num_nodes), aug_weight = aug_weight)  # Edge to node
            
            Xv = Xv * degV

            X = Xv 

            Xi = (1-alpha) * X + alpha * X0
            X = (1-beta) * Xi + beta * self.W(Xi)
            
            return X, Xe
            
        else : 
        
            N = X.shape[0]

            Xve = X[hyperedge_index[0]] # [nnz, C]
            Xe = scatter(Xve, hyperedge_index[1], dim=0, reduce='mean') # [E, C]
            Xe = Xe * degE 

            Xev = Xe[hyperedge_index[1]] # [nnz, C]
            Xv = scatter(Xev, hyperedge_index[0], dim=0, reduce='sum', dim_size=N) # [N, C]
            Xv = Xv * degV

            X = Xv 

            Xi = (1-alpha) * X + alpha * X0
            X = (1-beta) * Xi + beta * self.W(Xi)

            return X
    
    def reset_parameters(self):
        self.W.reset_parameters()

def get_degree_of_hypergraph(hyperedge_index, device) : 

    ones = torch.ones(hyperedge_index[0].shape[0], dtype = torch.int64).to(device)
    dV = scatter(src = ones, 
        index = hyperedge_index[0], reduce = 'sum')

    dE = scatter(src = dV[hyperedge_index[0]], 
                index= hyperedge_index[1], reduce = 'mean')

    dV = dV.pow(-0.5)
    dE = dE.pow(-0.5)
    dV[dV.isinf()] = 1
    dE[dE.isinf()] = 1

    del ones

    return dV.reshape(-1, 1), dE.reshape(-1, 1)

class UniGNNII(nn.Module):
    
    def __init__(self, in_dim, edge_dim, node_dim, drop_p = 0.5, num_layers=2, cached = False):
        super(UniGNNII, self).__init__()
        self.in_dim = in_dim
        self.edge_dim = edge_dim
        self.node_dim = node_dim
        self.num_layers = num_layers
        self.act = torch.nn.ReLU()
        self.DropLayer = torch.nn.Dropout(p=drop_p)
        self.convs = nn.ModuleList()

        self.lamda, self.alpha = 0.5, 0.1
        self.convs.append(torch.nn.Linear(self.in_dim, self.node_dim))
        for _ in range(self.num_layers) : 
            self.convs.append(UniGCNIIConv(self.node_dim, self.node_dim))
                
        self.reset_parameters()
        
    def reset_parameters(self):
        for conv in self.convs:
            conv.reset_parameters()

    def forward(self, x: Tensor, hyperedge_index: Tensor, num_nodes: int, num_edges: int) :
        
        degV, degE = get_degree_of_hypergraph(hyperedge_index, x.device) # Getting degree
        degV = degV.reshape(-1,1)
        degE = degE.reshape(-1,1)

        x = self.DropLayer(x)
        x = torch.relu(self.convs[0](x))
        x0 = x

        lamda, alpha = 0.5, 0.1
        
        e = None 

        conv_layers = self.convs[1:]
        for i, conv in enumerate(conv_layers): 
            x = self.DropLayer(x)
            beta = math.log(lamda/(i+1)+1)

            is_last_layer = (i == len(conv_layers) - 1)
            
            if is_last_layer: 
                x, e = conv(x, hyperedge_index, alpha, beta, x0, degV, degE, give_edge=True)
            else :
                x = conv(x, hyperedge_index, alpha, beta, x0, degV, degE, give_edge=False)
            
            x = torch.relu(x)

        return x, e