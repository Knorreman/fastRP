import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from torch.nn.functional import normalize

from fastrp import FastRP


class FastRPTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.edges_path = self.directory / "edges.pt"
        self.features_path = self.directory / "features.pt"
        # Include a repeated edge, a self-loop, a sink, and an unused node ID.
        torch.save(torch.tensor([[0, 1], [0, 1], [0, 3], [1, 1]]), self.edges_path)
        self.features = torch.tensor([[2.0, 1.0], [1.0, 0.0], [0.0, 0.0], [0.0, 2.0]])
        torch.save(self.features.to_sparse(), self.features_path)

    def test_propagation_matches_dense_reference(self):
        directed_adjacency = torch.tensor(
            [
                [0.0, 2.0, 0.0, 1.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0],
            ]
        )
        devices = ["cpu", "cuda:0"] if torch.cuda.is_available() else ["cpu"]
        for device in devices:
            for directed in (False, True):
                with self.subTest(device=device, directed=directed):
                    adjacency = directed_adjacency
                    if not directed:
                        adjacency = adjacency + adjacency.T
                    degrees = adjacency.sum(dim=1).clamp_min(1)
                    transition = adjacency / degrees[:, None]
                    expected = self.features * (degrees / 8).pow(-0.9)[:, None]

                    model = FastRP(
                        self.edges_path,
                        self.features_path,
                        k=3,
                        directed=directed,
                        device=device,
                    )
                    self.assertEqual(model.adj_mat.device, torch.device(device))
                    self.assertEqual(model.A.device, torch.device(device))
                    steps = model.run()
                    self.assertEqual(len(steps), 3)
                    for step in steps:
                        expected = normalize(transition @ expected, dim=1)
                        torch.testing.assert_close(step.cpu(), expected)

                    expected = (
                        self.features * (degrees / adjacency.sum()).pow(-0.9)[:, None]
                    )
                    raw = model.run(propagation="raw")
                    displayed = model.run(propagation="normalized-hops")
                    for raw_step, displayed_step in zip(raw, displayed, strict=True):
                        expected = transition @ expected
                        torch.testing.assert_close(raw_step.cpu(), expected)
                        torch.testing.assert_close(
                            displayed_step.cpu(), normalize(expected, dim=1)
                        )

    def test_random_projection_uses_local_seed(self):
        state = torch.random.get_rng_state()
        first = FastRP(self.edges_path, d=32, seed=7).run()
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        second = FastRP(self.edges_path, d=32, seed=7).run()
        torch.testing.assert_close(first, second)
        self.assertEqual(first[0].shape, (4, 32))

    def test_invalid_edges(self):
        for edges, message in (
            (torch.empty((0, 2), dtype=torch.long), "non-empty"),
            (torch.tensor([[0.0, 1.0]]), "integers"),
            (torch.tensor([[-1, 0]]), "non-negative"),
        ):
            with self.subTest(message=message):
                torch.save(edges, self.edges_path)
                with self.assertRaisesRegex(ValueError, message):
                    FastRP(self.edges_path)

    def test_cli_saves_weighted_embeddings(self):
        command = [
            sys.executable,
            "-m",
            "fastrp.run_fastRP",
            "--edges_path",
            str(self.edges_path),
            "--embeddings_path",
            str(self.features_path),
            "--output_path_prefix",
            f"{self.directory / 'output'}/",
            "--r0",
            "0.5",
            "--propagation",
            "raw",
            "--weights",
            "2,-1",
        ]
        subprocess.run(command, check=True, capture_output=True, timeout=30)
        saved = torch.load(
            self.directory / "output" / "features_2.0_-1.0.pt", weights_only=True
        )
        first, second = FastRP(self.edges_path, self.features_path, k=2).run(
            propagation="raw"
        )
        torch.testing.assert_close(saved, 0.5 * self.features + 2 * first - second)

        command[-1] = "2,nope"
        invalid = subprocess.run(
            command, check=False, capture_output=True, text=True, timeout=30
        )
        self.assertEqual(invalid.returncode, 2)
        self.assertIn("--weights must be a comma-separated list", invalid.stderr)
