import math
from pathlib import Path

import torch
from torch import Tensor
from torch.nn.functional import normalize

PROPAGATION_MODES = ("legacy", "raw", "normalized-hops")


class FastRP:
    """Compute one node embedding matrix per graph propagation step."""

    def __init__(
        self,
        edges_path: str | Path,
        embeddings_path: str | Path | None = None,
        k: int = 3,
        s: int = 3,
        d: int = 8,
        beta: float = -0.9,
        directed: bool = False,
        device: str | torch.device = "cpu",
        seed: int = 42,
    ):
        for name, value in (("k", k), ("s", s), ("d", d)):
            if value < 1:
                raise ValueError(f"{name} must be >= 1, got {value}")
        if not math.isfinite(beta):
            raise ValueError(f"beta must be finite, got {beta}")

        self.device = torch.device(device)
        if self.device.type not in ("cpu", "cuda"):
            raise ValueError(f"expected a CPU or CUDA device, got {self.device}")
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(f"device '{device}' requested but CUDA is not available")

        self.k = k
        self.s = s
        self.d = d
        self.beta = beta

        coo = self._load_adj_matrix(edges_path, directed)
        n = coo.shape[0]
        rows = coo.indices()[0]
        # Coalescing sums repeated edges, so count their weights in each degree.
        degrees = torch.zeros(n, dtype=torch.float32, device=coo.device)
        degrees.index_add_(0, rows, coo.values())
        safe_degrees = degrees.clamp_min(1)
        self.adj_mat = coo.to_sparse_csr()
        self.A = torch.sparse_csr_tensor(
            self.adj_mat.crow_indices(),
            self.adj_mat.col_indices(),
            self.adj_mat.values() / safe_degrees[rows],
            size=coo.shape,
            check_invariants=True,
        )
        self._degrees = degrees

        if embeddings_path is None:
            self.R = self._random_projection(n, seed)
        else:
            embeddings = torch.load(
                embeddings_path, weights_only=True, map_location=self.device
            )
            if not isinstance(embeddings, Tensor) or embeddings.ndim != 2:
                raise ValueError("initial embeddings must be a 2D tensor")
            if embeddings.shape[0] != n or embeddings.shape[1] == 0:
                raise ValueError(
                    f"initial embeddings must have {n} rows and at least one column, "
                    f"got shape {tuple(embeddings.shape)}"
                )
            self.R = embeddings.detach().to_dense().float()
            self.d = self.R.shape[1]

    def _load_adj_matrix(self, edges_path: str | Path, directed: bool) -> Tensor:
        edges = torch.load(edges_path, weights_only=True, map_location="cpu")
        if (
            not isinstance(edges, Tensor)
            or edges.layout != torch.strided
            or edges.ndim != 2
            or edges.shape[1] != 2
            or edges.shape[0] == 0
        ):
            raise ValueError("edges must be a non-empty dense tensor of shape [E, 2]")
        if edges.dtype not in (
            torch.int64,
            torch.int32,
            torch.int16,
            torch.int8,
            torch.uint8,
        ):
            raise ValueError("edge node IDs must be integers")

        min_id, max_id = edges.aminmax()
        if min_id.item() < 0:
            raise ValueError("edge node IDs must be non-negative")
        n = max_id.item() + 1
        # Validate IDs on the host before transferring the original edge list.
        edges = edges.to(device=self.device, dtype=torch.long)
        if not directed:
            edges = torch.cat((edges, edges.flip((1,))))

        values = torch.ones(edges.shape[0], dtype=torch.float32, device=edges.device)
        return torch.sparse_coo_tensor(
            edges.T, values, (n, n), check_invariants=True
        ).coalesce()

    def _random_projection(self, n: int, seed: int) -> Tensor:
        generator = torch.Generator(device="cpu").manual_seed(seed)
        samples = torch.rand(n, self.d, generator=generator, dtype=torch.float32)
        threshold = 1 / (2 * self.s)
        magnitude = math.sqrt(self.s)
        projection = torch.zeros_like(samples)
        projection.masked_fill_(samples < threshold, magnitude)
        projection.masked_fill_(samples > 1 - threshold, -magnitude)
        return projection.to(self.device)

    def run(self, *, propagation: str = "legacy") -> list[Tensor]:
        """Return one embedding per hop, with the selected normalization."""
        if propagation not in PROPAGATION_MODES:
            raise ValueError(f"unknown propagation mode: {propagation}")

        volume = (
            2 * len(self._degrees) if propagation == "legacy" else self._degrees.sum()
        )
        scale = (self._degrees.clamp_min(1) / volume).pow(self.beta)
        current = self.R * scale[:, None]
        embeddings = []
        for _ in range(self.k):
            current = torch.sparse.mm(self.A, current)
            if propagation == "legacy":
                current = normalize(current, dim=1)
            # The authors' notebook normalizes hops for merging only.
            output = (
                normalize(current, dim=1)
                if propagation == "normalized-hops"
                else current
            )
            embeddings.append(output)
        return embeddings
