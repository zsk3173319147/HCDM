import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch_scatter import scatter_add



def reconstruction_loss(x, y, alpha=1):
    x = F.normalize(x, p=2, dim=1)
    y = F.normalize(y, p=2, dim=1)
    loss = (1 - (x * y).sum(dim=1)).pow_(alpha)
    loss = loss.mean()
    return loss

def struct_loss(
    node_embeds: Tensor,     
    hyperedge_embeds: Tensor, 
    hyperedge_index: Tensor,
    temperature: float = 0.5
) -> Tensor:

    node_embeds_norm = F.normalize(node_embeds, p=2, dim=1)
    hyperedge_embeds_norm = F.normalize(hyperedge_embeds, p=2, dim=1)
    sim_matrix = torch.matmul(node_embeds_norm, hyperedge_embeds_norm.t()) / temperature
    node_idx, edge_idx = hyperedge_index
    label_matrix = torch.zeros_like(sim_matrix)
    label_matrix[node_idx, edge_idx] = 1
    log_probs = F.log_softmax(sim_matrix, dim=1)
    loss_per_node = - (label_matrix * log_probs).sum(dim=1)
    num_positive_pairs_per_node = label_matrix.sum(dim=1)
    non_zero_mask = num_positive_pairs_per_node > 0
    loss = (loss_per_node[non_zero_mask] / num_positive_pairs_per_node[non_zero_mask]).mean()
    return loss