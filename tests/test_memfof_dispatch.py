"""Exercise MEMFOF backend routing on CPU without model weights."""

import runpy
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np


share_memfof = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "open4dgs-fast/prep_run.py")
)["share_memfof"]


class FakeTensor:
    def __init__(self, array):
        self.array = array

    def permute(self, *dims):
        return FakeTensor(self.array.transpose(dims))

    def unsqueeze(self, dim):
        return FakeTensor(np.expand_dims(self.array, dim))

    def __getitem__(self, key):
        return FakeTensor(self.array[key])

    def to(self, device):
        return self

    def float(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.array


class MemfofDispatchTest(unittest.TestCase):
    def test_oversized_uses_original_and_keeps_scale_small_uses_fast_cache(self):
        fallback_calls, model_calls = [], []

        class Backend:
            max_side = 32
            device = "cpu"

            def triplet_flows(self, *images):
                fallback_calls.append(images)
                scale = self.max_side / max(images[1].shape[:2])
                flow = np.ones((2, 16, 32), dtype=np.float16)
                return flow, flow, scale

            def _model(self, inp, *, fmap_cache):
                model_calls.append((inp.array.shape, fmap_cache))
                flow = np.ones((1, 2, 32, 32), dtype=np.float32)
                both = SimpleNamespace(unbind=lambda dim: (FakeTensor(flow), FakeTensor(flow)))
                return {"flow": [both], "fmap_cache": [object() for _ in range(3)]}

        torch = SimpleNamespace(
            from_numpy=FakeTensor,
            float16=np.float16,
            inference_mode=nullcontext,
            autocast=lambda *args, **kwargs: nullcontext(),
        )
        stats = share_memfof(SimpleNamespace(MemfofTemporalBackend=Backend), torch, keep=12)
        backend = Backend()
        large = tuple(np.zeros((32, 64, 3), np.uint8) for _ in range(3))
        small = tuple(np.full((16, 32, 3), i, np.uint8) for i in range(3))
        backend.choose_precision(*large)
        flow, _, scale = backend.triplet_flows(*large)
        self.assertEqual(len(fallback_calls), 1)
        self.assertIs(fallback_calls[0][1], large[1])
        self.assertEqual((flow.shape, scale), ((2, 16, 32), 0.5))
        self.assertIsNone(stats["half"])
        self.assertEqual(model_calls, [])

        fast = backend.triplet_flows(*small)
        self.assertEqual((fast[0].shape, fast[0].dtype, fast[2]), ((2, 16, 32), np.float16, 1.0))
        np.testing.assert_array_equal(fast[0], np.ones((2, 16, 32)))
        self.assertEqual(len(model_calls), 3)  # FP32/FP16 probe + normal call
        self.assertTrue(stats["half"])
        self.assertIs(backend.triplet_flows(*small)[0], fast[0])
        self.assertEqual(len(model_calls), 3)
        self.assertEqual(stats["reused"], 1)
