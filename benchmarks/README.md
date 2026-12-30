# FastRP citation-network benchmarks

The benchmark uses the public Planetoid splits for Cora, CiteSeer, and PubMed, and the official chronological split for ogbn-arxiv. It uses the full graph and available node attributes to generate transductive embeddings. The training split supplies labels to a frozen linear ridge probe, the validation split selects the probe regularization, and the test split supplies accuracy and macro F1. [Planetoid splits](https://pytorch-geometric.readthedocs.io/en/stable/generated/torch_geometric.datasets.Planetoid.html), [OGB node benchmarks](https://ogb.stanford.edu/docs/nodeprop/#ogbn-arxiv).

## Methods

- **FastRP** uses 128 dimensions, three equally weighted steps, the package defaults for the degree exponent and projection sparsity, and random initial vectors. **FastRP + features** starts with node features, adds a self-weight of one, and projects input features to 128 dimensions with a seeded Gaussian projection when needed.
- **Spectral** uses 128 singular vectors of the symmetrically degree-normalized adjacency, weighted by the square root of the singular values.
- **DeepWalk** uses 128 dimensions, eight walks per node, 20 nodes per walk, window five, and five skip-gram epochs with hierarchical softmax and one worker. This configuration was run on the three Planetoid graphs. [DeepWalk paper](https://arxiv.org/abs/1403.6652).
- **Feature diffusion** averages the original node features and three row-normalized adjacency steps with self-loops. The projected control uses the same 128-dimensional initial features as FastRP for each matching seed.

All graph methods use a simple undirected version of the graph. The linear probe uses L2-normalized representations and selects its regularization from 0.01, 0.1, 1, 10, and 100. Seeded methods use seeds 13, 42, and 71. Original features and full-width diffusion are deterministic.

## Reproduce

Use the project's PyTorch environment with optional benchmark dependencies installed.

```sh
python -m pip install torch-geometric==2.8.1 scikit-learn==1.10.0 gensim==4.4.0
PYTHONHASHSEED=0 PYTHONPATH=src python benchmarks/node_classification.py \
    --data-dir /tmp/fastrp-benchmark --output /tmp/fastrp-benchmark/results.json
```

The measured FastRP code matches `master` at `a9b6429`. The host used a Ryzen 7 5800X with CPU affinity set to two physical cores, an RTX 2070 SUPER, Python 3.12.3, and PyTorch 2.10.0+cu128. CPU numerical libraries were limited to two threads. The GPU was shared with the desktop, with no competing compute process visible at the start.

FastRP timings are medians of seven warmed repetitions with alternating CPU and CUDA order. They include loading prepared tensor files, graph setup, propagation, the weighted sum, and returning the result to CPU. Dataset download and canonicalization, the linear probe, and writing the final embedding to disk are outside the timing. Feature projection is outside the repeated FastRP timing. The spectral and DeepWalk timings use the three quality runs and start from the prepared in-memory adjacency. DeepWalk timing includes generating and writing the walk corpus and fitting skip-gram. Speed comparisons reflect these measured configurations and start points.

## Results

| Dataset | Nodes | Undirected edges | Train / validation / test |
| --- | ---: | ---: | ---: |
| Cora | 2,708 | 5,278 | 140 / 500 / 1,000 |
| CiteSeer | 3,327 | 4,552 | 120 / 500 / 1,000 |
| PubMed | 19,717 | 44,324 | 60 / 500 / 1,000 |
| ogbn-arxiv | 169,343 | 1,157,799 | 90,941 / 29,799 / 48,603 |

### Embedding quality

Test accuracy / macro F1, in percent. Seeded rows report means across three seeds.

| Representation | Cora | CiteSeer | PubMed | ogbn-arxiv |
| --- | ---: | ---: | ---: | ---: |
| FastRP | 44.1 / 44.0 | 30.1 / 28.6 | 38.1 / 36.8 | 33.3 / 4.8 |
| Spectral | 70.1 / 69.4 | 47.6 / 45.0 | 65.1 / 62.6 | 50.2 / 20.2 |
| DeepWalk | 67.4 / 66.6 | 45.9 / 42.7 | 68.5 / 66.4 | — |
| Original features | 60.6 / 59.0 | 61.5 / 58.6 | 73.0 / 73.2 | 46.8 / 16.3 |
| Projected features | 40.6 / 38.8 | 38.9 / 36.6 | 63.2 / 63.4 | 46.8 / 16.3 |
| FastRP + features | 65.0 / 64.1 | 56.6 / 52.7 | 75.5 / 74.8 | 57.9 / 23.9 |
| Projected feature diffusion | 67.9 / 67.5 | 60.6 / 56.4 | 74.4 / 74.3 | 59.7 / 25.8 |
| Feature diffusion | 80.3 / 79.0 | 71.9 / 68.6 | 79.1 / 78.5 | 59.7 / 25.8 |

### Embedding runtime

Median milliseconds. A dash means the baseline was outside the measured suite for that dataset.

| Dataset | Graph-only FastRP CPU | Graph-only FastRP CUDA | Feature FastRP CPU | Feature FastRP CUDA | Spectral CPU | DeepWalk CPU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cora | 5.7 | 3.7 | 7.3 | 2.4 | 85.5 | 5,583.2 |
| CiteSeer | 3.9 | 3.4 | 2.7 | 1.8 | 93.9 | 6,026.9 |
| PubMed | 43.7 | 16.9 | 32.3 | 6.3 | 420.3 | 48,590.7 |
| ogbn-arxiv | 881.5 | 230.1 | 790.0 | 122.8 | 10,202.4 | — |

### FastRP graph-only runtime by stage

| Dataset | CPU setup ms | CPU propagation and output ms | CUDA setup ms | CUDA propagation and output ms |
| --- | ---: | ---: | ---: | ---: |
| Cora | 3.0 | 2.8 | 3.2 | 0.5 |
| CiteSeer | 3.0 | 1.0 | 2.9 | 0.5 |
| PubMed | 16.8 | 27.0 | 14.6 | 2.3 |
| ogbn-arxiv | 341.1 | 542.6 | 167.4 | 62.6 |

[Per-seed scores and individual runtime samples](results-2026-12-30.json).
