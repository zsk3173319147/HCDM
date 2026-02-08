import argparse
import yaml
import torch
import random
import numpy as np
from torch_geometric.data import Data
from easydict import EasyDict as edict

from model.data_loader import DatasetLoader
from model.model import LatentDiffusion 
from model.evaluation import linear_evaluation
from analysis import diagnose_noise_schedule,calculate_cka

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def _to_plain_dict(d):
    if isinstance(d, dict):
        return {k: _to_plain_dict(v) for k, v in d.items()}
    elif isinstance(d, (list, tuple)):
        return [_to_plain_dict(v) for v in d]
    else:
        return d

def run_single(cfg, seed):

    set_seed(seed) 
    device = torch.device(f"cuda:{cfg.environment.gpu}" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*20} Run Seed: {seed} {'='*20}")

    dataset_loader = DatasetLoader()
    data = dataset_loader.load(cfg.environment.dataset).to(device)
    pyg_data = Data(
        x=data.features.float(), 
        hyperedge_index=data.hyperedge_index,
        y=data.labels, 
        num_nodes=data.num_nodes, 
        num_edges=data.num_edges
    ).to(device)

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
    # diagnose_noise_schedule(model, pyg_data, steps=10)

    print(f"Training for {cfg.training.epochs} epochs...")
    for epoch in range(1, cfg.training.epochs + 1):
        model.train()
        optimizer.zero_grad()
        loss, loss_item = model(pyg_data)
        loss.backward()
        optimizer.step()
        scheduler.step(loss)
        
        if epoch % cfg.training.log_interval == 0:
            print(f"  Epoch {epoch:03d}: Loss = {loss.item():.4f}")

    print(f"\n--- Starting Evaluation (20 Splits) ---")
    model.eval()
    with torch.no_grad():
        final_representations = model.embed(pyg_data, T_list=cfg.evaluation.T_list)
        z0_raw, _ = model.encoder(pyg_data.x, pyg_data.hyperedge_index, pyg_data.num_nodes, pyg_data.num_edges)
        
        # cka_score_z0_r=calculate_cka(z0_raw,final_representations)
        # cka_score_z0_x=calculate_cka(z0_raw,pyg_data.x)
        # cka_score_r_x=calculate_cka(final_representations,pyg_data.x)

        # print(f"CKA Similarity (z0 vs Rep): {cka_score_z0_r:.4f}")
        # print(f"CKA Similarity (z0 vs X): {cka_score_z0_x:.4f}")
        # print(f"CKA Similarity (X vs Rep): {cka_score_r_x:.4f}")


    num_eval_splits = 20
    test_accs = []
    
    for i in range(num_eval_splits):
        masks = data.generate_random_split(seed=i) 

        res = linear_evaluation(
            z=final_representations, 
            labels=pyg_data.y, 
            masks=masks, 
            lr=cfg.evaluation.eval_lr, 
            max_epoch=cfg.evaluation.eval_epochs, 
            verbose=False,   
            split_idx=i     
        )
        
        test_accs.append(res[2]) 
        
    avg_acc = np.mean(test_accs)
    std_acc = np.std(test_accs)
    print(f"\n{'='*20} Final Result {'='*20}")
    print(f"Seed {seed} Result: {avg_acc:.2f}% ± {std_acc:.2f}%")
    
    return avg_acc

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True)
    args = parser.parse_args()

    with open(args.config, 'r') as f:
        cfg = edict(yaml.safe_load(f))

    seeds = cfg.environment.get('seeds', [42])
    if not isinstance(seeds, list): seeds = [seeds]
    
    results = []
    for seed in seeds:
        results.append(run_single(cfg, seed))

    print("\n当前实验配置：")
    print(yaml.safe_dump(_to_plain_dict(cfg), sort_keys=False, allow_unicode=True, default_flow_style=False))


    if len(results) > 1:
        print(f"\n{'='*30}")
        print(f"Overall Performance ({len(seeds)} seeds): {np.mean(results):.2f}% ± {np.std(results):.2f}%")