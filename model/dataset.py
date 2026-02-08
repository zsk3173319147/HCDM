from typing import Optional
import os.path as osp
import pickle
import torch
from torch.utils.data import random_split


class BaseDataset(object):
    def __init__(self, type: str, name: str, device: str = 'cpu'):
        self.type = type
        self.name = name
        self.device = device
        if self.type in ['cocitation', 'coauthorship']:
            self.dataset_dir = osp.join('data','dataset', self.type, self.name) 
        else:
            self.dataset_dir = osp.join('data','dataset', self.name)
        self.split_dir = osp.join(self.dataset_dir, 'splits')

        self.load_dataset()
        self.preprocess_dataset()

    def load_dataset(self):
        with open(osp.join(self.dataset_dir, 'features.pickle'), 'rb') as f:
            self.features = pickle.load(f)
        with open(osp.join(self.dataset_dir, 'hypergraph.pickle'), 'rb') as f:
            self.hypergraph = pickle.load(f)
        with open(osp.join(self.dataset_dir, 'labels.pickle'), 'rb') as f:
            self.labels = pickle.load(f)

    def load_splits(self, seed: int):
        with open(osp.join(self.split_dir, f'{seed}.pickle'), 'rb') as f:
            splits = pickle.load(f)
        return splits
        
    def preprocess_dataset(self):
        unique_hyperedges = {} 
        for edge_name, nodes in self.hypergraph.items():
            if not nodes:
                continue
            node_set = frozenset(sorted(nodes)) 
            if node_set not in unique_hyperedges:
                unique_hyperedges[node_set] = edge_name

        self.edge_to_num = {}
        self.num_to_edge = {}
        processed_hypergraph = {}
        
        for i, node_set in enumerate(unique_hyperedges.keys()):
            original_edge_name = unique_hyperedges[node_set]
            self.edge_to_num[original_edge_name] = i
            self.num_to_edge[i] = original_edge_name
            processed_hypergraph[i] = list(node_set)

        self.processed_hypergraph = processed_hypergraph
        
        incidence_matrix = []
        for edge_id, nodes in self.processed_hypergraph.items():
            for node_id in nodes:
                incidence_matrix.append([node_id, edge_id])

        if not incidence_matrix:
            print("Warning: No valid hyperedges left after preprocessing.")
            self.hyperedge_index = torch.LongTensor(0, 2).T.contiguous()
            self.num_nodes = self.features.shape[0] 
            self.num_edges = 0
        else:
            self.hyperedge_index = torch.LongTensor(incidence_matrix).T.contiguous()
            self.num_nodes = self.features.shape[0] 
            max_node_in_edges = int(self.hyperedge_index[0].max()) + 1
            if self.num_nodes < max_node_in_edges:
                print(f"Warning: Max node index in edges ({max_node_in_edges-1}) "
                      f"is larger than num nodes in features ({self.num_nodes-1})."
                      f"Adjusting num_nodes.")
                self.num_nodes = max_node_in_edges

            self.num_edges = len(self.processed_hypergraph)
        if hasattr(self.features, 'toarray'):
            feat_data = self.features.toarray()
        else:
            feat_data = self.features
        self.features = torch.tensor(feat_data, dtype=torch.float32)
        self.labels = torch.LongTensor(self.labels)

        if len(self.labels) != self.num_nodes:
            print(f"Warning: Number of labels ({len(self.labels)}) does not match "
                  f"number of nodes ({self.num_nodes}). Padding or truncating labels.")
            new_labels = torch.zeros(self.num_nodes, dtype=torch.long)
            min_len = min(len(self.labels), self.num_nodes)
            new_labels[:min_len] = self.labels[:min_len]
            self.labels = new_labels

        if self.hyperedge_index.numel() > 0:
            unique_nodes, node_counts = torch.unique(self.hyperedge_index[0], return_counts=True)
            Dn = torch.zeros(self.num_nodes, dtype=torch.float)
            Dn[unique_nodes] = node_counts.float()
            
            unique_edges, edge_counts = torch.unique(self.hyperedge_index[1], return_counts=True)
            De = torch.zeros(self.num_edges, dtype=torch.float)
            De[unique_edges] = edge_counts.float()
        else:
            Dn = torch.zeros(self.num_nodes, dtype=torch.float)
            De = torch.zeros(self.num_edges, dtype=torch.float)
        
        self.Dn = Dn
        self.De = De

        self.to(self.device)

    def to(self, device: str):
        self.features = self.features.to(device)
        self.hyperedge_index = self.hyperedge_index.to(device)
        self.labels = self.labels.to(device)
        self.device = device
        return self

    def generate_random_split(self, train_ratio: float = 0.1, val_ratio: float = 0.1,
                              seed: Optional[int] = None, use_stored_split: bool = False):
        if use_stored_split:
            splits = self.load_splits(seed)
            train_mask = torch.tensor(splits['train_mask'], dtype=torch.bool, device=self.device)
            val_mask = torch.tensor(splits['val_mask'], dtype=torch.bool, device=self.device)
            test_mask = torch.tensor(splits['test_mask'], dtype=torch.bool, device=self.device)

        else:
            num_train = int(self.num_nodes * train_ratio)
            num_val = int(self.num_nodes * val_ratio)
            num_test = self.num_nodes - (num_train + num_val)

            if seed is not None:
                generator = torch.Generator().manual_seed(seed)
            else:
                generator = torch.default_generator

            train_set, val_set, test_set = random_split(
                torch.arange(0, self.num_nodes), (num_train, num_val, num_test), 
                generator=generator)
            train_idx, val_idx, test_idx = \
                train_set.indices, val_set.indices, test_set.indices
            train_mask = torch.zeros((self.num_nodes,), device=self.device).to(torch.bool)
            val_mask = torch.zeros((self.num_nodes,), device=self.device).to(torch.bool)
            test_mask = torch.zeros((self.num_nodes,), device=self.device).to(torch.bool)

            train_mask[train_idx] = True
            val_mask[val_idx] = True
            test_mask[test_idx] = True

        return [train_mask, val_mask, test_mask]



class CoraCocitationDataset(BaseDataset):
    def __init__(self, **kwargs):
        super().__init__('cocitation', 'cora', **kwargs)


class CiteseerCocitationDataset(BaseDataset):
    def __init__(self, **kwargs):
        super().__init__('cocitation', 'citeseer', **kwargs)


class PubmedCocitationDataset(BaseDataset):
    def __init__(self, **kwargs):
        super().__init__('cocitation', 'pubmed', **kwargs)


class CoraCoauthorshipDataset(BaseDataset):
    def __init__(self, **kwargs):
        super().__init__('coauthorship', 'cora', **kwargs)


class DBLPCoauthorshipDataset(BaseDataset):
    def __init__(self, **kwargs):
        super().__init__('coauthorship', 'dblp', **kwargs)


class ZooDataset(BaseDataset):
    def __init__(self, **kwargs):
        super().__init__('etc', 'zoo', **kwargs)


class NewsDataset(BaseDataset):
    def __init__(self, **kwargs):
        super().__init__('etc', '20newsW100', **kwargs)


class MushroomDataset(BaseDataset):
    def __init__(self, **kwargs):
        super().__init__('etc', 'Mushroom', **kwargs)

class YelpDataset(BaseDataset):
    def __init__(self, **kwargs):
        super().__init__('etc', 'yelpRestaurant', **kwargs)

class NTU2012Dataset(BaseDataset):
    def __init__(self, **kwargs):
        super().__init__('cv', 'NTU2012', **kwargs)


class ModelNet40Dataset(BaseDataset):
    def __init__(self, **kwargs):
        super().__init__('cv', 'ModelNet40', **kwargs)