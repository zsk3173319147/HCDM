# HCDM: Controlled Diffusion Model for Hypergraph Representation Learning

HCDM learns node representations from node features and hypergraph structure without using labels. It applies controlled noise to node embeddings and combines the decoder's hidden states at several noise levels. This PyTorch implementation supports **node classification** and **node clustering** on eight datasets.

[Installation](#installation) · [Quick start](#quick-start) · [Datasets](#datasets) · [Evaluation](#evaluation) · [Model](#model)

## Installation

The repository includes all eight preprocessed datasets. Clone it and create a Python 3.11 environment.

```bash
git clone https://github.com/zsk3173319147/HCDM.git
cd HCDM
conda create -n hcdm python=3.11 -y
conda activate hcdm
```

The following commands install PyTorch 2.4.1 and the matching PyG extension for CUDA 11.8 on Linux or Windows.

```bash
python -m pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install torch-scatter==2.1.2 --only-binary=:all: -f https://data.pyg.org/whl/torch-2.4.0+cu118.html
python -m pip install torch-geometric==2.6.1 numpy==2.0.1 scipy==1.16.0 scikit-learn==1.7.1 PyYAML==6.0.2 easydict==1.13
```

For a CPU-only build, replace `cu118` with `cpu` in both URLs. For other builds, follow the [PyTorch](https://pytorch.org/get-started/previous-versions/) and [PyG](https://pytorch-geometric.readthedocs.io/en/2.6.1/install/installation.html) installation guides.

## Quick start

From the repository root, run one pretraining epoch on Cora-C with a single seed. This creates a separate `cora_quick.yaml` and leaves the benchmark configuration unchanged.

```bash
python -c "from pathlib import Path
import yaml
cfg = yaml.safe_load(Path('config/cora_c.yaml').read_text())
cfg['environment']['seeds'] = [0]
cfg['training']['epochs'] = 1
Path('cora_quick.yaml').write_text(yaml.safe_dump(cfg))"
python train.py --config cora_quick.yaml
python cluster_train.py --config cora_quick.yaml
```

Each script trains its own model. `train.py` prints test accuracy over 20 splits. `cluster_train.py` prints ACC, NMI, ARI and macro-F1. Use this short run to check the pipeline and the dataset configurations below for full training.

## Datasets

The [data loader](model/dataset.py) merges hyperedges with identical node sets. The table shows how many hyperedges are in the [preprocessed files](data/dataset) and how many remain after this step.

| Dataset | Configuration | Nodes | Stored hyperedges | Unique hyperedges | Features | Classes |
|---|---|---:|---:|---:|---:|---:|
| Cora-C | [cora_c.yaml](config/cora_c.yaml) | 1,434 | 1,579 | 1,483 | 1,433 | 7 |
| Citeseer | [citeseer.yaml](config/citeseer.yaml) | 1,458 | 1,079 | 1,004 | 3,703 | 6 |
| Pubmed | [pubmed.yaml](config/pubmed.yaml) | 3,840 | 7,963 | 7,531 | 500 | 3 |
| Cora-A | [cora_a.yaml](config/cora_a.yaml) | 2,388 | 1,072 | 970 | 1,433 | 7 |
| DBLP | [dblp.yaml](config/dblp.yaml) | 41,302 | 22,363 | 20,865 | 1,425 | 6 |
| 20NewsW100 | [20news.yaml](config/20news.yaml) | 16,242 | 100 | 100 | 100 | 4 |
| Mushroom | [Mushroom.yaml](config/Mushroom.yaml) | 8,124 | 298 | 293 | 22 | 2 |
| ModelNet40 | [ModelNet40.yaml](config/ModelNet40.yaml) | 12,311 | 12,311 | 10,630 | 100 | 40 |

Cora-C and Cora-A use co-citation and co-authorship hyperedges, respectively.

## Evaluation

For a full Cora-C run, use the commands below. To switch datasets, replace the configuration path with one from the table.

```bash
python train.py --config config/cora_c.yaml
python cluster_train.py --config config/cora_c.yaml
```

Set `environment.gpu` to a visible GPU index in the selected YAML file. Some configurations use indices 1–3. If only one GPU is visible, use `0`. Both scripts fall back to the CPU when CUDA is unavailable.

### Node classification

[train.py](train.py) runs unsupervised pretraining for each of five seeds. For each seed, it freezes the embeddings and trains a fresh linear classifier on each of 20 random splits. Each split assigns 10% of the nodes to training, 10% to validation and 80% to testing. The final accuracy and standard deviation are computed across the five seed-level means.

### Node clustering

[cluster_train.py](cluster_train.py) normalizes each node embedding to unit length and runs K-means with the number of clusters set to the number of classes. Each seed uses 10 K-means runs with `n_init=10` per run. The script aligns cluster IDs to class labels by Hungarian matching for ACC and macro-F1, then reports the mean and standard deviation across seeds.

## Model

The [encoder](model/layer.py) passes messages from nodes to hyperedges and back. During training, [HCDM](model/model.py) perturbs the node embeddings at a sampled timestep and trains a hypergraph U-Net to recover the clean embeddings. A [structural loss](model/loss.py) encourages each node to match its incident hyperedges.

At each selected timestep, HCDM takes the final hidden state of the [U-Net decoder](model/mlp_hgnn.py) just before the reconstruction head. It concatenates these states across time. With `K` timesteps and hidden width `h`, each node has `K × h` features.

For Cora-C, the four zero-based indices in `evaluation.T_list = [10, 20, 25, 30]` and a hidden width of 512 give an embedding matrix of shape `[1434, 2048]`.
