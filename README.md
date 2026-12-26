# BOURNE
Code for the ICDE 2024 paper "BOURNE: Bootstrapped Self-supervised Learning Framework for Unified Graph Anomaly Detection".

## Correction to the DGraph ROC curves

Please do not use Figures 3(f) and 4(f) in [arXiv v1](https://arxiv.org/abs/2307.15244v1) or [v2](https://arxiv.org/abs/2307.15244v2) as evidence of DGraph performance. In Figure 3(f), the BOURNE curve duplicates the BlogCatalog SL-GAD curve in Figure 3(d). In Figure 4(f), the ROC steps are inconsistent with the reported count of 20,312 anomalous edges under ordinary unweighted evaluation. Due to the absence of the original predictions, labels and sample IDs, we cannot establish the exact cause or recover the original results. We apologize for these errors.

A correction is planned for arXiv v3. See the [arXiv submission history](https://arxiv.org/abs/2307.15244#submission-history) for the public version status.

## DGraphFin rerun

The [300-epoch release](https://github.com/Jackson117/BOURNE/releases/tag/dgraph-rerun-2) contains a new experiment with a modified joint BOURNE model. Both tasks use the same seed-11 BOURNE checkpoint. Each comparison uses identical test IDs and labels within the task. All results below use the final epoch.

| Test set | Method | Epochs | ROC AUC | Average precision |
|---|---|---:|---:|---:|
| Nodes | Modified BOURNE | 300 | 0.727368 | 0.029022 |
| Nodes | DOMINANT, calibrated | 300 | 0.488996 | 0.011294 |
| Injected edges | Modified BOURNE | 300 | 0.892969 | 0.032027 |
| Injected edges | GAE | 300 | 0.717905 | 0.010264 |

[Figure 3(f), nodes](https://github.com/Jackson117/BOURNE/releases/download/dgraph-rerun-2/Fig3f.pdf) · [Figure 4(f), injected edges](https://github.com/Jackson117/BOURNE/releases/download/dgraph-rerun-2/Fig4f.pdf) · [Test scores and ROC coordinates](https://github.com/Jackson117/BOURNE/releases/download/dgraph-rerun-2/DGraph_ROC_300.xlsx)

We resumed both baselines from the [30-epoch comparison](https://github.com/Jackson117/BOURNE/releases/tag/dgraph-rerun-1) with the optimizer and random states restored. DOMINANT test AUC rose from 0.470219 to 0.488996 and remained below 0.5. GAE test AUC fell from 0.719270 to 0.717905. The original score directions, BOURNE predictions and splits are unchanged. For GAE, we accelerated sampled graph assembly and sparse aggregation from epoch 84. Four comparison batches, including a partial batch, gave identical embeddings, losses and gradients to the PyG implementation.

The model uses a predictor, node and incident-edge alignment, and feature reconstruction. It augments 17 standardized, clipped features with two log-degree features. Node scores combine alignment and a latent direction defined by out-degree and missingness. Edge scores combine endpoint distances in online, target and reconstructed representations. We fixed the score weights using validation data at epoch 2. We used the 30-epoch test results to decide whether to continue training, so the final evaluation is exploratory. We used one inference pass, whereas the paper specifies 160.

DOMINANT uses the full graph with calibrated structural initialization and adjusted learning rates after the original decoder produced all zeros. GAE uses sampled subgraphs. Simple controls also matter here. A degree and missingness score reached 0.7303 node AUC, and raw endpoint distance reached 0.9256 edge AUC. The injection rule favors distant endpoints, so edge results measure synthetic anomaly detection.

### Data and splits

Download `dgraphfin.npz` from [DGraphFin](https://dgraph.xinye.com/dataset) and put it in the repository root. The loader checks the archive SHA-256 against `95470dab2c48523f7118a92204c090de37a957bb053bd5841c7bdba09558ba85`.

| Zero-based IDs in dgraph_splits.npz | Train | Validation | Test | Test positives |
|---|---:|---:|---:|---:|
| node_train, node_valid, node_test | 857,899 | 183,862 | 183,840 | 2,326 |
| edge_train, edge_valid, edge_test | 2,592,549 | 865,167 | 863,595 | 4,084 |

Nodes use the official masks, excluding background classes 2 and 3 from evaluation. Append `injected_edges` to the 4,300,999 original edge rows without reordering. The appended 20,312 rows are positives. With seed 20241225, we selected 10,156 sources and connected each to the two most distant of 50 sampled non-neighbors by raw feature distance. Edge partitions group by source node using seed 812347. The train IDs are the remaining partition. Training is transductive and uses the entire augmented graph without labels, including test nodes and edges.

### Reproduce the scores

From the repository root, use Python 3.10 and a separate CPU environment. Download the following assets manually or with GitHub CLI into a clean directory.

```bash
gh release download dgraph-rerun-2 --repo Jackson117/BOURNE --pattern 'bourne_dgraph_300.pt' --pattern 'dgraph_splits.npz' --pattern 'DGraph_ROC_300.xlsx'
python -m pip install torch==2.6.0 torch-geometric==2.6.1 numpy==1.26.4 scipy==1.11.4 scikit-learn==1.4.2 tqdm==4.67.1
python NAD/train_node.py --dgraph dgraphfin.npz --checkpoint bourne_dgraph_300.pt
```

The command prints test metrics and saves `dgraph_run/node_test.npz` and `dgraph_run/edge_test.npz`, each with `id`, `label` and `score`. The same arguments work with `EAD/train_edge.py`. Run either entry point once. To train from scratch, omit `--checkpoint` and use `--epochs 300`. The CPU run uses batches of 2,048, AdamW at 0.001 and EMA decay 0.99. From epoch 31 it uses an equivalent fixed-tree computation. Numerical results can vary by platform.

The first two sheets of `DGraph_ROC_300.xlsx` hold the test IDs, labels and both prediction scores. The next four hold the FPR and TPR coordinates. The final two sheets list metrics and baseline training records for epochs 31–300. Intermediate checkpoint paths refer to the training workspace. The release includes the final baseline checkpoints as `dominant_dgraph_300.pt` and `gae_dgraph_300.pt`. The BOURNE command above runs only the joint model. To check all four curves without training or downloading DGraphFin, install `openpyxl` and run the following with scikit-learn.

```python
from openpyxl import load_workbook
from sklearn.metrics import auc, average_precision_score, roc_curve

book = load_workbook("DGraph_ROC_300.xlsx", read_only=True, data_only=True)
for sheet in book.worksheets[:2]:
    rows = sheet.values
    columns = next(rows)
    _, labels, ours, baseline = zip(*rows)
    for name, scores in zip(columns[2:], (ours, baseline)):
        fpr, tpr, _ = roc_curve(labels, scores)
        print(sheet.title, name, auc(fpr, tpr), average_precision_score(labels, scores))
book.close()
```

## Original experiments

### Dependencies
+ python==3.8.13
+ torch_geometric==2.3.0
+ matplotlib==3.5.1
+ networkx==3.1
+ numpy==1.21.6
+ scipy==1.8.0
+ sklearn==0.24.1
+ torch==2.0.0
+ tqdm==4.65.0

### Node Anomaly Detection
To train and evaluate on Cora:
```
cd NAD
```
```
python train_node.py --dataset cora --layer_sizes 256 --epochs 500 --batch_size 2000 --lr 0.001 --alpha 1.0 --beta 0.4 --eval_rounds 200 --cudaID 0
```

### Edge Anomaly Detection
To train and evaluate on Cora:
```
cd EAD
```
```
python train_edge.py --dataset cora --layer_sizes 256 --epochs 500 --batch_size 2000 --lr 0.001 --alpha 1.0 --beta 0.4 --eval_rounds 200 --cudaID 0
```

### Reference
```bibtex
@inproceedings{liu2024bourne,
  title={Bourne: Bootstrapped self-supervised learning framework for unified graph anomaly detection},
  author={Liu, Jie and He, Mengting and Shang, Xuequn and Shi, Jieming and Cui, Bin and Yin, Hongzhi},
  booktitle={2024 IEEE 40th International Conference on Data Engineering (ICDE)},
  pages={2820--2833},
  year={2024},
  organization={IEEE}
}
```
