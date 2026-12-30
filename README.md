# FastRP

Compute graph node embeddings with PyTorch using [Fast Random Projection](https://arxiv.org/abs/1908.11512).

## Install

Requires Python 3.10 or later and PyTorch 2.10 or later. From the repository root:

```sh
python -m pip install .
```

For a CPU-only or CUDA-specific build, install PyTorch using the [PyTorch installation selector](https://pytorch.org/get-started/locally/) before installing FastRP.

## Command line

```sh
fastrp --edges_path edges.pt --dims 100 --weights 1.0,1.0 --output_path_prefix results/
```

This saves a CPU tensor to `results/no_init_100_1.0_1.0.pt`. The edge file must be a non-empty integer tensor of shape `[E, 2]` saved with `torch.save`. Node IDs are zero-based, and output row `i` represents node `i`. The row count is the largest node ID plus one. Repeated edges contribute according to their multiplicity.

FastRP adds reverse edges by default. Pass `--directed` to use each pair as supplied. For a directed edge `(u, v)`, row `u` aggregates from row `v`, using outgoing degrees for scaling. Pass `--device cuda:0` to build the graph and propagate embeddings on CUDA.

To start from an existing `[N, d]` feature tensor, pass `--embeddings_path features.pt`. The tensor's width determines the output dimension. The CLI adds the original feature tensor weighted by `--r0` to the weighted sum of the propagation steps.

Use `--sparsity` to set the inverse density of the random projection. The default `legacy` propagation mode normalizes each step before the next hop. The `raw` mode implements the unnormalized recurrence and degree scaling from Algorithm 1 of the paper. The `normalized-hops` mode uses that recurrence and normalizes each hop before the weighted sum, as in the authors' BlogCatalog notebook.

See the [tuning report](benchmarks/TUNING.md) for measured configurations, including late-hop weights and the accuracy and runtime tradeoffs of wider embeddings.

## Python API

```python
from fastrp import FastRP

steps = FastRP("edges.pt", d=100, k=2, seed=42).run()
```

`run()` returns one row-normalized embedding tensor per propagation step.

Run the tests with `python -m unittest discover -s tests` after installing the package.
