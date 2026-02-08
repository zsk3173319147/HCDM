import argparse
import yaml
import torch
import random
import numpy as np
from torch_geometric.data import Data
from easydict import EasyDict as edict
from sklearn.cluster import KMeans
from sklearn.preprocessing import normalize
from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score, f1_score
from scipy.optimize import linear_sum_assignment

from model.data_loader import DatasetLoader
from model.model import LatentDiffusion 

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True

def get_clustering_metrics(labels, embeddings, num_runs=10):
    """完全对齐TriCL的聚类评估逻辑：L2正则 -> K-Means(x10) -> 匈牙利算法 -> Macro-F1"""
    # 1. L2 Normalize
    embeddings = normalize(embeddings, norm='l2', axis=1)
    num_classes = int(labels.max()) + 1
    metrics = {'acc': [], 'nmi': [], 'ari': [], 'f1': []}

    for i in range(num_runs):
        # 2. K-Means
        kmeans = KMeans(n_clusters=num_classes, random_state=i, n_init=10)
        clusters = kmeans.fit_predict(embeddings)
        
        # 3. 匈牙利算法计算ACC和对齐标签
        D = max(clusters.max(), labels.max()) + 1
        w = np.zeros((D, D), dtype=np.int64)
        for j in range(len(clusters)):
            w[clusters[j], labels[j]] += 1
        row_ind, col_ind = linear_sum_assignment(w.max() - w)
        
        # 映射预测标签
        mapped_clusters = np.zeros_like(clusters)
        for cluster_id in np.unique(clusters):
            idx = np.where(row_ind == cluster_id)[0]
            if idx.size > 0:
                mapped_clusters[clusters == cluster_id] = col_ind[idx[0]]

        # 4. 计算指标
        acc = w[row_ind, col_ind].sum() / len(clusters)
        nmi = normalized_mutual_info_score(labels, clusters)
        ari = adjusted_rand_score(labels, clusters)
        f1 = f1_score(labels, mapped_clusters, average='macro') # 必须是 Macro

        metrics['acc'].append(acc)
        metrics['nmi'].append(nmi)
        metrics['ari'].append(ari)
        metrics['f1'].append(f1)

    return {k: np.mean(v) * 100 for k, v in metrics.items()}

def run_single(cfg, seed):
    set_seed(seed) 
    device = torch.device(f"cuda:{cfg.environment.gpu}" if torch.cuda.is_available() else "cpu")
    
    # 数据加载
    dl = DatasetLoader()
    data = dl.load(cfg.environment.dataset).to(device)
    pyg_data = Data(x=data.features.float(), hyperedge_index=data.hyperedge_index, 
                    num_nodes=data.num_nodes, num_edges=data.num_edges).to(device)

    # 模型初始化
    model = LatentDiffusion(
        encoder_in_dim=pyg_data.x.shape[1],
        latent_dim=cfg.model.latent_dim,
        encoder_layers=cfg.model.encoder_layers, 
        loss_weight=cfg.model.loss_weight,
        denoiser_hidden_dim=cfg.model.denoiser_hidden_dim,
        denoiser_layers=cfg.model.denoiser_layers, 
        denoiser_dropout=cfg.model.denoiser_dropout,
        T=cfg.diffusion.T, 
        beta_schedule=cfg.diffusion.beta_schedule,
        beta_start=cfg.diffusion.beta_start, 
        beta_end=cfg.diffusion.beta_end,
        cached_conv=cfg.model.cached_conv, 
        row_norm_conv=cfg.model.row_norm_conv
    ).to(device)
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.training.lr, weight_decay=cfg.training.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=100)

    # 训练
    print(f"Seed {seed}: Training start...")
    for epoch in range(1, cfg.training.epochs + 1):
        model.train()
        optimizer.zero_grad()
        loss, _ = model(pyg_data)
        loss.backward()
        optimizer.step()
        scheduler.step(loss)

    # 评估
    model.eval()
    with torch.no_grad():
        final_rep = model.embed(pyg_data, T_list=cfg.evaluation.T_list)
        metrics = get_clustering_metrics(data.labels.cpu().numpy(), final_rep.cpu().numpy())
    
    print(f"Seed {seed} Result: ACC={metrics['acc']:.2f}, NMI={metrics['nmi']:.2f}")
    return metrics

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True)
    args = parser.parse_args()

    with open(args.config, 'r') as f:
        cfg = edict(yaml.safe_load(f))

    seeds = cfg.environment.get('seeds', [42])
    if not isinstance(seeds, list): seeds = [seeds]
    
    all_res = {'acc': [], 'nmi': [], 'ari': [], 'f1': []}
    for seed in seeds:
        res = run_single(cfg, seed)
        for k in all_res: all_res[k].append(res[k])

    print(f"\n{'='*10} Final Results ({len(seeds)} Seeds) {'='*10}")
    print(f"Dataset: {cfg.environment.dataset}")
    for k in ['acc', 'nmi', 'ari', 'f1']:
        print(f"{k.upper()}: {np.mean(all_res[k]):.2f} ± {np.std(all_res[k]):.2f}")