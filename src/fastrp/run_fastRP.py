import argparse
import logging
import math
from pathlib import Path

import torch

from ._fastRP import PROPAGATION_MODES, FastRP

logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="FastRP graph embeddings")
    parser.add_argument(
        "--edges_path", required=True, type=Path, help="PyTorch edge tensor [E, 2]"
    )
    parser.add_argument(
        "--embeddings_path", type=Path, help="Initial PyTorch node embeddings [N, d]"
    )
    parser.add_argument(
        "--beta", default=-0.9, type=float, help="Degree exponent (default: -0.9)"
    )
    parser.add_argument(
        "--dims", default=100, type=int, help="Random projection width (default: 100)"
    )
    parser.add_argument(
        "--sparsity",
        default=3,
        type=int,
        help="Inverse projection density (default: 3)",
    )
    parser.add_argument(
        "--propagation",
        choices=PROPAGATION_MODES,
        default="legacy",
        help="Hop normalization mode (default: legacy)",
    )
    parser.add_argument(
        "--weights",
        default="1.0,1.0",
        help="Comma-separated iteration weights (default: 1.0,1.0)",
    )
    parser.add_argument(
        "--r0",
        default=1.0,
        type=float,
        help="Weight for supplied initial embeddings (default: 1.0)",
    )
    parser.add_argument(
        "--output_path_prefix",
        required=True,
        help="Directory and optional filename prefix for the output .pt file",
    )
    parser.add_argument(
        "--directed", action="store_true", help="Use edges in the supplied direction"
    )
    parser.add_argument(
        "--device", default="cpu", help="PyTorch device, e.g. 'cpu' or 'cuda:0'"
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true", help="Enable debug logging"
    )
    args = parser.parse_args()

    try:
        weights = [float(weight) for weight in args.weights.split(",")]
    except ValueError:
        parser.error("--weights must be a comma-separated list of numbers")
    if not all(map(math.isfinite, weights)):
        parser.error("--weights must be finite")
    if args.embeddings_path is not None and not math.isfinite(args.r0):
        parser.error("--r0 must be finite")

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s: %(message)s",
    )
    model = FastRP(
        edges_path=args.edges_path,
        embeddings_path=args.embeddings_path,
        k=len(weights),
        s=args.sparsity,
        d=args.dims,
        beta=args.beta,
        directed=args.directed,
        device=args.device,
    )
    logger.debug(
        "Embedding %d nodes on %s for %d steps", model.R.shape[0], model.device, model.k
    )

    combined = torch.zeros_like(model.R)
    base = f"no_init_{model.d}"
    if args.embeddings_path is not None:
        combined.add_(model.R, alpha=args.r0)
        base = args.embeddings_path.stem
    for weight, embedding in zip(
        weights, model.run(propagation=args.propagation), strict=True
    ):
        combined.add_(embedding, alpha=weight)

    weight_suffix = "_".join(str(weight) for weight in weights)
    full_path = Path(f"{args.output_path_prefix}{base}_{weight_suffix}.pt")
    full_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(combined.cpu(), full_path)
    logger.info("Saved embeddings to %s", full_path)


if __name__ == "__main__":
    main()
