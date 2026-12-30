"""Benchmark frozen node representations on public citation-network splits."""

import argparse
import gzip
import json
import statistics
import time
from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile

import numpy as np
import torch
from gensim.models import Word2Vec
from scipy import sparse
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import f1_score
from sklearn.preprocessing import normalize
from sklearn.random_projection import GaussianRandomProjection
from sklearn.utils.extmath import randomized_svd
from threadpoolctl import threadpool_limits
from torch_geometric.datasets import Planetoid

from fastrp import FastRP

DATASETS = ("Cora", "CiteSeer", "PubMed", "ogbn-arxiv")
ARXIV_URL = "https://snap.stanford.edu/ogb/data/nodeproppred/arxiv.zip"
DIM = 128
STEPS = 3
SEEDS = (13, 42, 71)
ALPHAS = (0.01, 0.1, 1.0, 10.0, 100.0)
REPEATS = 7


def load_data(name, root):
    if name != "ogbn-arxiv":
        data = Planetoid(str(root / name), name, split="public")[0]
        return (
            data.edge_index.numpy(),
            data.x.numpy(),
            data.y.numpy(),
            (data.train_mask.numpy(), data.val_mask.numpy(), data.test_mask.numpy()),
        )

    path = root / "arxiv.zip"
    if not path.exists():
        temporary = path.with_suffix(".download")
        urlretrieve(ARXIV_URL, temporary)
        temporary.replace(path)
    with ZipFile(path) as archive:

        def read(member, dtype):
            with (
                archive.open(f"arxiv/{member}.csv.gz") as compressed,
                gzip.GzipFile(fileobj=compressed) as source,
            ):
                return np.loadtxt(source, dtype=dtype, delimiter=",")

        edges = read("raw/edge", np.int64).T
        features = read("raw/node-feat", np.float32)
        labels = read("raw/node-label", np.int64)
        splits = tuple(
            read(f"split/time/{split}", np.int64)
            for split in ("train", "valid", "test")
        )
    return edges, features, labels, splits


def simple_adjacency(edges, nodes):
    shape = (nodes, nodes)
    graph = sparse.csr_matrix(
        (np.ones(edges.shape[1], dtype=np.float32), edges), shape=shape
    )
    graph = graph + graph.T
    graph.setdiag(0)
    graph.eliminate_zeros()
    graph.data.fill(1)
    return graph


def fast_rp(edge_path, device, seed, feature_path=None):
    if device == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    model = FastRP(edge_path, feature_path, d=DIM, k=STEPS, seed=seed, device=device)
    if device == "cuda":
        torch.cuda.synchronize()
    setup = time.perf_counter()
    combined = model.R.clone() if feature_path else torch.zeros_like(model.R)
    for step in model.run():
        combined.add_(step)
    embedding = combined.cpu().numpy()
    stop = time.perf_counter()
    return embedding, {
        "setup_ms": (setup - start) * 1000,
        "propagate_ms": (stop - setup) * 1000,
        "total_ms": (stop - start) * 1000,
    }


def spectral(graph, seed):
    degree = np.maximum(1, np.asarray(graph.sum(axis=1)).ravel())
    scale = sparse.diags(degree**-0.5)
    vectors, values, _ = randomized_svd(
        scale @ graph @ scale, DIM, n_iter=7, random_state=seed
    )
    return vectors * np.sqrt(values)


def deepwalk(graph, seed, corpus):
    rng = np.random.default_rng(seed)
    nodes = graph.shape[0]
    starts = np.repeat(np.arange(nodes), 8)
    rng.shuffle(starts)
    walks = np.empty((len(starts), 20), dtype=np.int32)
    walks[:, 0] = starts
    for step in range(1, walks.shape[1]):
        current = walks[:, step - 1]
        left, right = graph.indptr[current], graph.indptr[current + 1]
        active = left != right
        walks[:, step] = current
        indices = left[active] + rng.integers(right[active] - left[active])
        walks[active, step] = graph.indices[indices]

    np.savetxt(corpus, walks, fmt="%d")
    # Use one worker and the Python hash seed for repeatable skip-gram training.
    model = Word2Vec(
        corpus_file=str(corpus),
        vector_size=DIM,
        window=5,
        min_count=1,
        sg=1,
        hs=1,
        negative=0,
        epochs=5,
        workers=1,
        seed=seed,
    )
    return model.wv[[str(node) for node in range(nodes)]]


def diffuse(graph, features):
    with_self = graph + sparse.eye(graph.shape[0], dtype=np.float32, format="csr")
    inverse_degree = 1 / np.asarray(with_self.sum(axis=1)).ravel()
    transition = sparse.diags(inverse_degree) @ with_self
    total = current = features.copy()
    for _ in range(STEPS):
        current = transition @ current
        total = total + current
    return total / (STEPS + 1)


def project_features(features, seed):
    if features.shape[1] <= DIM:
        return features
    return GaussianRandomProjection(n_components=DIM, random_state=seed).fit_transform(
        features
    )


def probe(embedding, labels, splits):
    train, validation, test = splits
    embedding = normalize(embedding)
    train_x, train_y = embedding[train], labels[train]
    val_x, val_y = embedding[validation], labels[validation]
    best_accuracy = -1.0
    for alpha in ALPHAS:
        model = RidgeClassifier(alpha=alpha).fit(train_x, train_y)
        accuracy = float(model.score(val_x, val_y))
        if accuracy > best_accuracy:
            best_accuracy, best_model, best_alpha = accuracy, model, alpha
    predictions = best_model.predict(embedding[test])
    expected = labels[test]
    return {
        "val_accuracy": best_accuracy,
        "accuracy": float((predictions == expected).mean()),
        "macro_f1": float(f1_score(expected, predictions, average="macro")),
        "alpha": best_alpha,
    }


def benchmark(name, root, devices):
    edges, features, labels, splits = load_data(name, root)
    graph = simple_adjacency(edges, len(labels))
    rows, cols = sparse.triu(graph, k=1).nonzero()
    if max(rows.max(), cols.max()) != len(labels) - 1:
        raise ValueError(f"{name}: FastRP would omit trailing isolated nodes")

    data_dir = root / "prepared" / name
    data_dir.mkdir(parents=True, exist_ok=True)
    edge_path = data_dir / "edges.pt"
    feature_path = data_dir / "features.pt"
    torch.save(
        torch.from_numpy(np.stack((rows, cols), axis=1).astype(np.int64)), edge_path
    )
    result = {
        "nodes": len(labels),
        "edges": len(rows),
        "splits": [
            int(split.sum() if split.dtype == bool else len(split)) for split in splits
        ],
        "quality": {},
        "runtime": {},
    }
    print(f"{name}: {len(labels):,} nodes, {len(rows):,} undirected edges", flush=True)

    for mode in ("graph", "features"):
        initial = None
        if mode == "features":
            projected = project_features(features, 42)
            torch.save(torch.from_numpy(np.ascontiguousarray(projected)), feature_path)
            initial = feature_path
        ref = {}
        timings = {device: [] for device in devices}
        for rep in range(REPEATS + 1):
            order = devices[:: (-1 if rep % 2 else 1)]
            for device in order:
                embedding, elapsed = fast_rp(edge_path, device, 42, initial)
                if rep:
                    timings[device].append(elapsed)
                else:
                    ref[device] = embedding
        if "cuda" in ref:
            np.testing.assert_allclose(ref["cuda"], ref["cpu"], atol=5e-5, rtol=5e-5)
        for device, samples in timings.items():
            result["runtime"][f"FastRP/{mode}/{device}"] = samples

    def assess(method, seeds, builder):
        scores = []
        for seed in seeds:
            start = time.perf_counter()
            representation = builder(seed)
            elapsed = (time.perf_counter() - start) * 1000
            scores.append(
                {
                    "seed": seed,
                    "embedding_ms": elapsed,
                    **probe(representation, labels, splits),
                }
            )
        result["quality"][method] = scores
        median_accuracy = statistics.median(score["accuracy"] for score in scores)
        print(f"  {method}: median test accuracy {median_accuracy:.3f}", flush=True)

    assess("Original features", (42,), lambda _: features)
    assess("Projected features", SEEDS, lambda seed: project_features(features, seed))
    assess("Feature diffusion", (42,), lambda _: diffuse(graph, features))
    assess(
        "Projected feature diffusion",
        SEEDS,
        lambda seed: diffuse(graph, project_features(features, seed)),
    )
    assess("Spectral", SEEDS, lambda seed: spectral(graph, seed))
    if name != "ogbn-arxiv":
        assess(
            "DeepWalk",
            SEEDS,
            lambda seed: deepwalk(graph, seed, data_dir / "walks.txt"),
        )
    assess("FastRP", SEEDS, lambda seed: fast_rp(edge_path, "cpu", seed)[0])

    def with_features(seed):
        projected = project_features(features, seed)
        torch.save(torch.from_numpy(np.ascontiguousarray(projected)), feature_path)
        return fast_rp(edge_path, "cpu", seed, feature_path)[0]

    assess("FastRP + features", SEEDS, with_features)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    args.data_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    devices = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
    result = {}
    with threadpool_limits(limits=args.threads):
        for name in args.datasets:
            result[name] = benchmark(name, args.data_dir, devices)
            args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
