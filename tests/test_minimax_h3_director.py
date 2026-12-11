"""CPU tests for the MiniMax H3 Director seed hunt helpers: grid layout and candidate pick.

Run with ComfyUI's venv:  python -I tests/test_minimax_h3_director.py   (pytest also collects it)
ComfyUI's root comes from COMFYUI_ROOT, or the custom_nodes parent of this repo.
"""

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # before torch is imported: nothing here may touch a GPU

import importlib.util
from pathlib import Path
import sys
import unittest
from unittest import mock

import torch

ROOT = Path(__file__).resolve().parents[1]
for candidate in (os.environ.get("COMFYUI_ROOT"), ROOT.parents[1]):
    if candidate and (Path(candidate) / "comfy").is_dir():
        sys.path.insert(0, str(candidate))
        break

import comfy.cli_args  # noqa: E402

comfy.cli_args.args.cpu = True
with mock.patch("torch.cuda.is_available", return_value=False):
    spec = importlib.util.spec_from_file_location("director_under_test", ROOT / "minimax_h3/director.py")
    director = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(director)


def clip(frames=6, h=64, w=112, value=0.5):
    return torch.full((frames, h, w, 3), value)


class GridTests(unittest.TestCase):
    def test_layouts_leave_no_empty_tile(self):
        for count, (rows, cols) in {1: (1, 1), 2: (1, 2), 3: (1, 3), 4: (2, 2)}.items():
            grid = director._grid([clip() for _ in range(count)], [f"{k + 1} seed {k}" for k in range(count)])
            self.assertEqual(tuple(grid.shape), (6, 64 * rows, 112 * cols, 3), count)

    def test_grid_clamps_to_the_shortest_candidate(self):
        grid = director._grid([clip(frames=6), clip(frames=4), clip(frames=5)], ["1", "2", "3"])
        self.assertEqual(grid.shape[0], 4)

    def test_wide_grid_is_scaled_to_2560(self):
        grid = director._grid([clip(frames=2, h=512, w=928) for _ in range(3)], ["1", "2", "3"])
        self.assertEqual(grid.shape[2], 2560)
        self.assertEqual(grid.shape[1] % 2, 0)

    def test_label_marks_the_corner_only(self):
        tile = director._label_frame(clip(frames=1, value=0.0), "1 seed 7")
        self.assertGreater(float(tile[0, :20, :40].max()), 0.0)
        self.assertEqual(float(tile[0, -10:, -10:].max()), 0.0)


class PickTests(unittest.TestCase):
    def candidates(self, count):
        return [{"index": k + 1, "latent": {"samples": torch.full((1, 2), float(k))}, "seed": 100 + k}
                for k in range(count)]

    def test_pick_returns_latent_and_seed(self):
        node = director.MiniMaxH3PickCandidate()
        latent, seed = node.pick(self.candidates(3), 2)
        self.assertEqual(seed, 101)
        self.assertEqual(float(latent["samples"][0, 0]), 1.0)

    def test_pick_above_count_names_the_fix(self):
        node = director.MiniMaxH3PickCandidate()
        with self.assertRaises(ValueError) as ctx:
            node.pick(self.candidates(2), 3)
        self.assertIn("CANDIDATES", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
