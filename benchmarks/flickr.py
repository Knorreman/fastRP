"""Compare the package with the paper's 1%-labeled Flickr benchmark."""

import argparse
import json
import statistics
import time
from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from fastrp import FastRP

URL = "https://datasets.syr.edu/uploads/1283157931/Flickr-dataset.zip"
NODES = 80_513
GROUPS = 195
BETAS = (-0.9, -0.6, -0.3, 0)
WEIGHTS = (0.25, 1, 4, 16, 64)
SEED = 42


def load_flickr(path):
    if not path.exists():
        temporary = path.with_suffix(".download")
        urlretrieve(URL, temporary)
        temporary.replace(path)
    with ZipFile(path) as archive:
        with archive.open("Flickr-dataset/data/edges.csv") as source:
            edges = np.loadtxt(source, dtype=np.int64, delimiter=",") - 1
        with archive.open("Flickr-dataset/data/group-edges.csv") as source:
            memberships = np.loadtxt(source, dtype=np.int64, delimiter=",") - 1
    labels = np.zeros((NODES, GROUPS), dtype=bool)
    labels[tuple(memberships.T)] = True
    if edges.shape != (5_899_882, 2) or edges.max() != NODES - 1:
        raise ValueError(
            f"Unexpected Flickr edge list shape or node IDs: {edges.shape}"
        )
    edges_path = path.with_suffix(".pt")
    torch.save(torch.from_numpy(edges), edges_path)
    return edges_path, labels


def predict_scores(train_x, train_y, test_x, c):
    width, classes = train_x.shape[1], train_y.shape[1]
    coefficients = np.zeros((width, classes), dtype=np.float32)
    intercepts = np.full(classes, -np.inf, dtype=np.float32)
    positive = train_y.sum(axis=0)
    intercepts[positive == len(train_y)] = np.inf
    for label in np.flatnonzero((positive > 0) & (positive < len(train_y))):
        model = LogisticRegression(C=c, solver="liblinear", max_iter=500)
        model.fit(train_x, train_y[:, label])
        coefficients[:, label] = model.coef_[0]
        intercepts[label] = model.intercept_[0]
    return test_x @ coefficients + intercepts


def macro_f1(embedding, labels, train, test, c):
    expected = labels[test]
    logits = predict_scores(embedding[train], labels[train], embedding[test], c)
    ranked = np.argsort(logits, axis=1)[:, ::-1]
    top_k = np.arange(labels.shape[1]) < expected.sum(axis=1)[:, None]
    predictions = np.zeros_like(expected)
    np.put_along_axis(predictions, ranked, top_k, axis=1)
    return float(f1_score(expected, predictions, average="macro", zero_division=0))


def tune(edges, labels, device, train, validation):
    model = FastRP(edges, d=64, k=4, s=284, seed=SEED, device=device)
    candidates = []
    for beta in BETAS:
        model.beta = beta
        _, _, hop3, hop4 = model.run(propagation="normalized-hops")
        for weight in WEIGHTS:
            embedding = StandardScaler(copy=False).fit_transform(
                (hop3 + weight * hop4).cpu().numpy()
            )
            for c in (0.1, 1, 10):
                score = macro_f1(embedding, labels, train, validation, c)
                candidates.append(
                    {"beta": beta, "weight": weight, "c": c, "macro_f1": score}
                )
        print(
            f"Flickr validation beta={beta}: {max(row['macro_f1'] for row in candidates):.4f}",
            flush=True,
        )
    return max(candidates, key=lambda row: row["macro_f1"]), candidates


def final_scores(edges, labels, device, splits, name, config):
    width, sparsity, beta, weights, mode, c = config
    start = time.perf_counter()
    model = FastRP(
        edges, d=width, k=len(weights), s=sparsity, beta=beta, seed=SEED, device=device
    )
    embedding = torch.zeros_like(model.R)
    for weight, hop in zip(weights, model.run(propagation=mode), strict=True):
        if weight:
            embedding.add_(hop, alpha=weight)
    embedding = StandardScaler(copy=False).fit_transform(embedding.cpu().numpy())
    elapsed = time.perf_counter() - start
    scores = []
    for train, test in splits:
        scores.append(macro_f1(embedding, labels, train, test, c))
        print(f"{name} split {len(scores):2}: {scores[-1]:.4f}", flush=True)
    return {"config": config, "macro_f1": scores, "embedding_wall_seconds": elapsed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    edges, labels = load_flickr(args.data)
    labeled = np.flatnonzero(labels.any(axis=1))
    count = len(labeled) // 100
    validation, tune_train, remaining = np.split(
        np.random.default_rng(SEED).permutation(labeled), (count, count * 2)
    )
    # Both sets used during tuning remain outside the final training and test draws.
    splits = [
        np.split(np.random.default_rng(seed).permutation(remaining), (count,))
        for seed in range(10)
    ]
    with threadpool_limits(limits=4):
        selected, candidates = tune(edges, labels, args.device, tune_train, validation)
        print(f"Flickr selection: {selected}", flush=True)
        configs = {
            "previous settings": (128, 3, -0.9, (1, 1, 1), "legacy", selected["c"]),
            "tuned FastRP": (
                512,
                284,
                selected["beta"],
                (0, 0, 1, selected["weight"]),
                "normalized-hops",
                selected["c"],
            ),
        }
        result = {
            "labeled_nodes": len(labeled),
            "train_size": count,
            "test_size": len(remaining) - count,
            "selected": selected,
            "validation": candidates,
            "results": {},
        }
        for name, config in configs.items():
            output = final_scores(edges, labels, args.device, splits, name, config)
            result["results"][name] = output
            print(f"{name}: {statistics.mean(output['macro_f1']):.4f}", flush=True)
            args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
