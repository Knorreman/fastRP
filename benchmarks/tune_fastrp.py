"""Validation-only FastRP search for the public citation-network benchmarks."""

import argparse
import json
import math
import statistics
import time
from functools import partial
from itertools import product
from pathlib import Path

import numpy as np
import torch
from node_classification import ALPHAS, DATASETS, SEEDS, load_data, project_features
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits
from torch.nn.functional import normalize

from fastrp import FastRP

BETAS = (-0.9, -0.6, -0.3, 0.0)
MODES = ("legacy", "raw", "normalized-hops")
WEIGHTS = (
    (1, 0, 0, 0),
    (0, 1, 0, 0),
    (0, 0, 1, 0),
    (0, 0, 0, 1),
    (1, 1, 1, 0),
    (0, 1, 1, 0),
    (0, 0, 1, 1),
    (0, 0, 1, 4),
    (0, 0, 1, 16),
    (0, 1, 1, 1),
)
BASELINE = ("legacy", -0.9, (1, 1, 1, 0), 128, 3)
PAPER = ("normalized-hops", -0.64, (0, 0, 1, 6.67), 512, None)
LATE_WEIGHTS = (
    (0, 0, 0, 0, 1, 1),
    (0, 0, 0, 0, 1, 4),
    (0, 0, 0, 1, 0, 4),
    (0, 0, 0, 0, 0, 0, 1, 4),
    (0, 0, 1, 0, 1, 0, 1),
    (0, 0, 0, 1, 0, 1, 0, 1),
)


def indices(split):
    return split.nonzero()[0] if split.dtype == bool else split


def combine(hops, weights, initial=None):
    output = torch.zeros_like(hops[0]) if initial is None else initial.clone()
    for hop, weight in zip(hops, weights):
        if weight:
            output.add_(hop, alpha=weight)
    return output


def fit_and_validate(train_x, train_targets, val_x, val_y):
    mean = train_x.mean(0)
    centered = train_x - mean
    label_mean = train_targets.mean(0)
    gram = centered.T @ centered
    rhs = centered.T @ (train_targets - label_mean)
    regularized = gram.repeat(len(ALPHAS), 1, 1)
    regularized.diagonal(dim1=-2, dim2=-1).add_(gram.new_tensor(ALPHAS)[:, None])
    coef = torch.linalg.solve_ex(regularized, rhs.expand(len(ALPHAS), -1, -1)).result
    predicted = ((val_x - mean) @ coef + label_mean).argmax(dim=-1)
    scores = (predicted == val_y).float().mean(dim=-1)
    best = int(scores.argmax())
    return float(scores[best]), ALPHAS[best], mean, label_mean, coef[best]


def make_model(
    path, features, seed, device, tmp, *, width=128, sparsity=3, beta=-0.9, count=4
):
    if features is not None:
        torch.save(
            torch.from_numpy(np.ascontiguousarray(project_features(features, seed))),
            tmp,
        )
    return FastRP(
        path,
        tmp if features is not None else None,
        d=width,
        s=sparsity,
        beta=beta,
        k=count,
        device=device,
        seed=seed,
    )


def evaluate(
    config,
    edge_path,
    features,
    seed,
    device,
    tmp,
    row_indices,
    splits,
    labels,
    score_test,
):
    mode, beta, weights, width, sparsity = config
    sparsity = sparsity or max(3, round(math.sqrt(len(labels))))
    if device == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    count = max(i + 1 for i, weight in enumerate(weights) if weight)
    model = make_model(
        edge_path,
        features,
        seed,
        device,
        tmp,
        width=width,
        sparsity=sparsity,
        beta=beta,
        count=count,
    )
    hops = [step[row_indices] for step in model.run(propagation=mode)]
    embedding = combine(
        hops, weights, model.R[row_indices] if features is not None else None
    )
    if device == "cuda":
        torch.cuda.synchronize()
    elapsed = (time.perf_counter() - start) * 1000
    embedding = normalize(embedding, dim=1)
    train, val, test = splits
    val_score, alpha, mean, target_mean, coef = fit_and_validate(
        embedding[: len(train)],
        torch.nn.functional.one_hot(labels[train], int(labels.max()) + 1).float(),
        embedding[len(train) : len(train) + len(val)],
        labels[val],
    )
    result = {
        "seed": seed,
        "validation": val_score,
        "alpha": alpha,
        "embedding_ms": elapsed,
    }
    if score_test:
        pred = (
            (embedding[len(train) + len(val) :] - mean) @ coef + target_mean
        ).argmax(dim=1)
        result["accuracy"] = float((pred == labels[test]).float().mean())
        result["macro_f1"] = float(
            f1_score(labels[test].cpu(), pred.cpu(), average="macro")
        )
    return result


def runtime(config, edge_path, feature_path, nodes):
    mode, beta, weights, width, sparsity = config
    count = max(i + 1 for i, weight in enumerate(weights) if weight)
    timings = {}
    devices = ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",)
    for device in devices:
        samples = []
        for rep in range(6):
            if device == "cuda":
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            model = FastRP(
                edge_path,
                feature_path,
                d=width,
                k=count,
                beta=beta,
                s=sparsity or max(3, round(math.sqrt(nodes))),
                device=device,
            )
            embedding = combine(
                model.run(propagation=mode),
                weights,
                model.R if feature_path else None,
            ).cpu()
            elapsed = (time.perf_counter() - start) * 1000
            if rep:
                sample = {"ms": elapsed}
                if device == "cuda":
                    sample["peak_mib"] = torch.cuda.max_memory_allocated() / 1024**2
                samples.append(sample)
            del model, embedding
        timings[device] = samples
    return timings


def tune(name, root, device, long_hops):
    _, features, labels, split_masks = load_data(name, root)
    splits = tuple(
        torch.as_tensor(indices(split), device=device) for split in split_masks
    )
    labels = torch.as_tensor(labels, device=device)
    edge_path = root / "prepared" / name / "edges.pt"
    tmp = root / "prepared" / name / "tune-features.pt"
    train, val, test = splits
    search_rows = torch.cat((train, val))
    full_rows = torch.cat((train, val, test))
    targets = torch.nn.functional.one_hot(labels[train], int(labels.max()) + 1).float()
    result = {}
    for inputs in ("graph", "features"):
        with_features = inputs == "features"
        raw_features = features if with_features else None
        weights_grid = (
            WEIGHTS + LATE_WEIGHTS if long_hops and not with_features else WEIGHTS
        )
        count = max(map(len, weights_grid))
        # The feature search always uses the same width as the previous benchmark.
        model = make_model(edge_path, raw_features, 42, device, tmp, count=count)
        candidates = []
        for beta, mode in product(BETAS, MODES):
            model.beta = beta
            hops = [step[search_rows] for step in model.run(propagation=mode)]
            initial = model.R[search_rows] if with_features else None
            for weights in weights_grid:
                embedding = normalize(combine(hops, weights, initial), dim=1)
                accuracy = fit_and_validate(
                    embedding[: len(train)],
                    targets,
                    embedding[len(train) :],
                    labels[val],
                )[0]
                candidates.append((accuracy, (mode, beta, weights, 128, 3)))
        del model, hops, embedding, initial
        candidates.sort(key=lambda candidate: candidate[0], reverse=True)
        finalists = [config for _, config in candidates[:4]]
        if not with_features:
            finalists += [
                (mode, beta, weights, width, sparsity)
                for mode, beta, weights, _, _ in finalists[:2]
                for width, sparsity in ((128, None), (512, 3), (512, None))
            ]
            finalists.append(PAPER)
        finalists.append(BASELINE)

        score = partial(
            evaluate,
            edge_path=edge_path,
            features=raw_features,
            device=device,
            tmp=tmp,
            splits=splits,
            labels=labels,
        )

        ranking = [
            (
                statistics.mean(
                    score(config, seed=seed, row_indices=search_rows, score_test=False)[
                        "validation"
                    ]
                    for seed in SEEDS
                ),
                config,
            )
            for config in dict.fromkeys(finalists)
        ]
        best_val, best = max(ranking, key=lambda row: row[0])
        print(name, inputs, "selected", best, round(best_val, 4), flush=True)
        outputs = {
            "baseline": BASELINE,
            "tuned": best,
            "fixed late hops": ("legacy", -0.9, (0, 0, 1, 4), 128, 3),
            "raw recurrence only": ("normalized-hops", -0.9, (1, 1, 1, 0), 128, 3),
        }
        if not with_features:
            outputs["published notebook settings"] = PAPER
            best_matched = max(
                (row for row in ranking if row[1][3] == 128), key=lambda row: row[0]
            )[1]
            outputs["tuned 128d"] = best_matched
        result[inputs] = {
            "screening": candidates,
            "finalists": ranking,
            "test": {
                key: {
                    "config": conf,
                    "scores": [
                        score(conf, seed=seed, row_indices=full_rows, score_test=True)
                        for seed in SEEDS
                    ],
                }
                for key, conf in outputs.items()
            },
        }
        for key, output in result[inputs]["test"].items():
            print(
                f"  {key}: {statistics.mean(s['accuracy'] for s in output['scores']):.4f}",
                flush=True,
            )
        if with_features:
            torch.save(
                torch.from_numpy(np.ascontiguousarray(project_features(features, 42))),
                tmp,
            )
        result[inputs]["runtime"] = {
            key: runtime(
                outputs[key], edge_path, tmp if with_features else None, len(labels)
            )
            for key in ("baseline", "tuned", "tuned 128d")
            if key in outputs
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        required=True,
        help="Cache prepared by node_classification.py",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    parser.add_argument(
        "--long-hops",
        action="store_true",
        help="Include graph-only mixes through hop 8",
    )
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    result = {}
    with threadpool_limits(limits=2):
        for name in args.datasets:
            result[name] = tune(name, args.data_dir, args.device, args.long_hops)
            args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
