"""Check the BlogCatalog experiment against the authors' public graph and settings."""

import argparse
import json
import statistics
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlretrieve

import numpy as np
import torch
from scipy import sparse
from scipy.io import loadmat
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import normalize, scale
from sklearn.random_projection import SparseRandomProjection
from threadpoolctl import threadpool_limits

from fastrp import FastRP

BLOGCATALOG = "https://raw.githubusercontent.com/GTmac/FastRP/master/example_graphs/blogcatalog.mat"


def embed(graph, width, beta, weights, mode, sparse_projection):
    degree = np.asarray(graph.sum(axis=1)).ravel().clip(min=1)
    transition = sparse.diags(1.0 / degree) @ graph
    if sparse_projection:
        projection = SparseRandomProjection(n_components=width, random_state=42).fit(
            graph
        )
        current = projection.components_.T.toarray()
    else:
        samples = np.random.default_rng(42).random((graph.shape[0], width))
        current = np.sqrt(3) * ((samples < 1 / 6).astype(float) - (samples > 5 / 6))
    current *= (degree / graph.nnz)[:, None] ** beta
    total = np.zeros_like(current)
    for weight in weights:
        current = transition @ current
        if mode == "legacy":
            current = normalize(current)
        if weight:
            total += weight * (normalize(current) if mode == "notebook" else current)
    return scale(total)


def package_embedding(graph, device):
    with TemporaryDirectory() as directory:
        edge_path = Path(directory) / "edges.pt"
        rows, cols = sparse.triu(graph, k=1).nonzero()
        torch.save(torch.from_numpy(np.stack((rows, cols), axis=1)), edge_path)
        model = FastRP(edge_path, d=512, s=102, beta=-0.64, k=4, device=device)
    _, _, hop3, hop4 = model.run(propagation="normalized-hops")
    return scale((hop3 + 6.67 * hop4).cpu().numpy().astype(np.float64))


def score(embedding, labels):
    scores = []
    for split_seed in range(10):
        order = np.random.default_rng(split_seed).permutation(len(labels))
        train, test = np.split(order, [len(labels) // 10])
        probe = OneVsRestClassifier(
            LogisticRegression(C=0.1, solver="liblinear", max_iter=500)
        )
        probe.fit(embedding[train], labels[train])
        probabilities = probe.predict_proba(embedding[test])
        ranked = np.argsort(probabilities, axis=1)[:, ::-1]
        top_k = np.arange(labels.shape[1]) < labels[test].sum(axis=1)[:, None]
        predictions = np.zeros_like(labels[test])
        np.put_along_axis(predictions, ranked, top_k, axis=1)
        scores.append(
            float(f1_score(labels[test], predictions, average="macro", zero_division=0))
        )
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--device", default="cpu", help="Device for the package comparison"
    )
    options = parser.parse_args()
    if not options.data.exists():
        urlretrieve(BLOGCATALOG, options.data)
    data = loadmat(options.data, spmatrix=True)
    graph = data["network"].tocsr()
    labels = data["group"].toarray().astype(bool)
    paper_weights = (0, 0, 1, 6.67)
    configs = {
        "previous settings": (128, -0.9, (1, 1, 1), "legacy", False),
        "notebook settings with legacy recurrence": (
            512,
            -0.64,
            paper_weights,
            "legacy",
            True,
        ),
        "notebook settings": (512, -0.64, paper_weights, "notebook", True),
        "notebook settings with raw hop sum": (512, -0.64, paper_weights, "raw", True),
    }
    result = {}
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        for name, config in configs.items():
            scores = score(embed(graph, *config), labels)
            result[name] = {"config": config, "macro_f1": scores}
            print(f"{name}: {statistics.mean(scores):.4f}", flush=True)
        scores = score(package_embedding(graph, options.device), labels)
        result["package with notebook settings"] = {
            "config": [512, -0.64, paper_weights, "normalized-hops", 102],
            "macro_f1": scores,
        }
        print(
            f"package with notebook settings: {statistics.mean(scores):.4f}", flush=True
        )
    options.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
