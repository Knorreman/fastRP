# FastRP tuning and paper comparison

The previous [citation benchmark](README.md) used 128 dimensions, projection sparsity 3, degree exponent −0.9, and equal weights on hops 1–3. The [FastRP paper](https://arxiv.org/abs/1908.11512) uses 512 dimensions for its final embeddings and emphasizes hops 3–4. Its evaluation uses social and web graphs with multilabel classification, including BlogCatalog at 10% randomly sampled training nodes. The citation experiments use fixed single-label splits and a linear ridge probe.

Algorithm 1 propagates the raw output of each hop. The authors' [BlogCatalog notebook](https://github.com/GTmac/FastRP/blob/master/fast-random-projection-blogcatalog.ipynb) also propagates raw outputs, normalizes each hop for one of its weighted combinations, and standardizes the resulting columns. The package's existing mode feeds normalized output back into each propagation step.

## Search protocol

- Screen combinations of four degree exponents from −0.9 to 0, ten hop mixes, and three recurrence modes. This stage uses 128 dimensions, sparsity 3, and seed 42. For PubMed, an additional run includes six mixes that reach as far as hop 8.
- Retain the top four by validation accuracy. For graph-only embeddings, also try the top two at sparsities 3 and roughly √N, widths 128 and 512, and include the notebook's settings. Select finalists on mean validation accuracy over seeds 13, 42, and 71. Each ridge probe chooses its regularization on validation.
- Score the selected configuration and fixed ablations on the test split after selection. The feature runs keep the same 128-dimensional inputs as the earlier benchmark and include a self weight of one.
- The timing comparison returns the full weighted output to CPU and includes prepared file loading and graph construction. It excludes data preparation, the probe, and output-file writes. Reported timed runs are the median of five measurements after one warm-up per CPU or CUDA setting.

## Reproduce

Use the [benchmark dependencies and prepared data](README.md#reproduce). The citation reruns used PyTorch 2.10.0+cu128, a Ryzen 7 5800X restricted to two physical cores, and an RTX 2070 SUPER. The GPU was shared with the desktop, with no competing GPU compute job visible at the start.

```sh
PYTHONPATH=src python benchmarks/tune_fastrp.py \
    --data-dir /tmp/fastrp-benchmark --output /tmp/fastrp-tuning.json
PYTHONPATH=src python benchmarks/tune_fastrp.py \
    --data-dir /tmp/fastrp-benchmark --output /tmp/fastrp-pubmed-long-hops.json \
    --datasets PubMed --long-hops
PYTHONPATH=src python benchmarks/blogcatalog.py \
    --data /tmp/blogcatalog.mat --output /tmp/fastrp-blogcatalog.json
PYTHONPATH=src python benchmarks/flickr.py \
    --data /tmp/flickr.zip --output /tmp/fastrp-flickr.json --device cuda
```

## Comparison with the paper

The paper reports test macro F1 for multilabel classification. The runs below use its labeled training fractions, one-vs-rest LIBLINEAR logistic regression, and the DeepWalk evaluation convention of predicting each test node's known number of labels. The citation experiments in the next section use single-label accuracy and a different probe. [FastRP paper, Sections 4.3–4.6](https://arxiv.org/pdf/1908.11512) · [DeepWalk paper](https://arxiv.org/abs/1403.6652)

| Dataset | Labeled training fraction | Published FastRP | Published DeepWalk | This package |
| --- | ---: | ---: | ---: | ---: |
| WWW-10K | 1% | 26.92% | 25.54% | — |
| BlogCatalog | 10% | 23.43% | 21.30% | 22.85% |
| Flickr | 1% | 15.02% | 14.00% | 13.84% |

### BlogCatalog

The graph comes from the authors' repository and contains 10,312 nodes and 333,983 undirected edges. This check uses ten deterministic random 10% training splits, a one-vs-rest LIBLINEAR logistic probe with C=0.1, and the DeepWalk-style top-k evaluation using each held-out node's known label count. The notebook configuration uses the scikit-learn sparse projection, 512 dimensions, beta −0.64, and weights of 0, 0, 1, and 6.67. The original paper's split seeds and exact evaluator are unavailable in the public FastRP repository.

| Configuration | Test macro F1 |
| --- | ---: |
| Previous citation settings | 13.29% |
| Notebook settings with the package's original recurrence | 22.66% |
| Notebook settings and output normalization | 23.08% |
| Notebook settings with a raw hop sum | 22.02% |
| PyTorch package with notebook settings | 22.85% |
| Paper, Table 4 | 23.43% |

The notebook-style reference recovered 9.79 percentage points, including 0.42 points from changing the recurrence with the other settings fixed. The PyTorch package uses its own seeded projection at sparsity 102 and scores 0.58 points below the published result.

### Flickr

The original Tang–Liu graph has 80,513 labeled nodes, 5,899,882 undirected edges, and 195 groups. We reserved 805 nodes for validation and 805 for fitting the validation probe. The search used 64-dimensional embeddings and selected beta 0, fourth-hop weight 64, and logistic regression C=10. We held C fixed at 10 for both configurations. The final 512-dimensional package run used sparsity 284 and ten test draws, each with 805 training nodes and 78,098 test nodes. The tuning nodes were outside all final draws. [Data Lab Social Computing Data Repository, Syracuse University](https://flickr.datasets.syr.edu/)

The previous 128-dimensional configuration scored **8.02%** macro F1. Tuned FastRP scored **13.84%** (split standard deviation 0.45 percentage points), within 1.18 points of the paper. Local and published runs use different split seeds. The tuned embedding took 1.29 seconds of wall time on the RTX 2070 SUPER, including edge tensor loading, graph setup, propagation, return to CPU, and standardization. The paper reports 33.1 seconds of single-thread CPU process time for Flickr. The device and timing scope differ.

### WWW-10K

The paper used a 10,000-host subgraph selected by harmonic centrality from Common Crawl. The authors' public code repository ships BlogCatalog data and a BlogCatalog notebook. I could not locate the exact WWW-10K subgraph or label file, so this row uses the published scores only. [Authors' repository](https://github.com/GTmac/FastRP)

## Citation results

Test accuracy is the mean across three embedding seeds. PubMed uses the extended search.

| Dataset | Graph-only before | Tuned 128d | Tuned 512d | Spectral 128d | DeepWalk 128d |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cora | 44.1% | 60.5% | 69.1% | 70.1% | 67.4% |
| CiteSeer | 30.1% | 40.5% | 45.3% | 47.6% | 45.9% |
| PubMed | 38.1% | 69.1% | 70.6% | 65.1% | 68.5% |
| ogbn-arxiv | 33.3% | 47.4% | 58.3% | 50.2% | — |

| Dataset | FastRP + features before | Tuned FastRP + features | 128d feature diffusion |
| --- | ---: | ---: | ---: |
| Cora | 65.0% | 78.2% | 67.9% |
| CiteSeer | 56.6% | 66.3% | 60.6% |
| PubMed | 75.5% | 77.0% | 74.4% |
| ogbn-arxiv | 57.9% | 62.1% | 59.7% |

All selected graph-only configurations used the package’s legacy recurrence. Shifting the same 128-dimensional, sparsity-3, beta −0.9 configuration to hop weights `0,0,1,4` raised accuracy by 7.1–13.9 points across the four datasets. Changing the recurrence alone with the original weights reduced graph-only accuracy on every dataset. The 512-dimensional PubMed score rose from 61.1% with four hops to 70.6% with eight.

### Selected graph-only settings

| Dataset | Width | Beta | Sparsity | Hop weights |
| --- | ---: | ---: | ---: | --- |
| Cora | 128 | -0.3 | 52 | `0,0,1,4` |
| Cora | 512 | 0 | 52 | `0,0,1,4` |
| CiteSeer | 128 | 0 | 3 | `0,0,1,1` |
| CiteSeer | 512 | -0.3 | 58 | `0,0,1,1` |
| PubMed | 128 | -0.9 | 3 | `0,0,0,0,0,0,1,4` |
| PubMed | 512 | 0 | 3 | `0,0,0,0,0,0,1,4` |
| ogbn-arxiv | 128 | 0 | 412 | `0,0,1,4` |
| ogbn-arxiv | 512 | 0 | 412 | `0,0,1,4` |

For example, the 128-dimensional PubMed configuration is:

```sh
fastrp --edges_path pubmed.pt --device cuda:0 --dims 128 --sparsity 3 \
    --beta -0.9 --weights 0,0,0,0,0,0,1,4 --output_path_prefix results/
```

### Graph-only latency

Each cell shows CPU / CUDA wall time in milliseconds.

| Dataset | Previous 128d | Tuned 128d | Tuned 512d |
| --- | ---: | ---: | ---: |
| Cora | 3.3 / 2.8 | 6.6 / 2.6 | 34.3 / 19.5 |
| CiteSeer | 3.6 / 3.1 | 7.7 / 3.2 | 27.0 / 11.0 |
| PubMed | 47.4 / 22.3 | 92.4 / 16.8 | 483.1 / 113.7 |
| ogbn-arxiv | 1,015.0 / 240.5 | 1,109.4 / 223.8 | 3,898.5 / 968.1 |

[Validation finalists, per-seed test accuracy and macro F1, and runtime samples](tuning-results-2026-12-30.json).
