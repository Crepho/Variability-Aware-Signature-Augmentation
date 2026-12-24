"""Protocol checks that require no biometric data."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from data_io import features, read
from run import SPLITS
from training import development, pairs
from verification import eer


class Protocol(unittest.TestCase):
    def test_partition(self):
        for name, sessions, n, users, evaluation in [
            ("msds", 2, 10, 402, 200),
            ("mcyt", 1, 25, 330, 100),
        ]:
            w, a, t = SPLITS[name]
            self.assertEqual(users - w - a, evaluation)
            dev = torch.empty(w, sessions, 2, n, 1)
            self.assertEqual(
                len(development(dev[:, :, :, :t])), 3264 if sessions == 2 else 5200
            )
            self.assertEqual(
                len(development(dev[:, :, :, t:])), 816 if sessions == 2 else 1300
            )

    def test_pair_counts(self):
        for s, n, total in [(2, 10, (19000, 40000)), (1, 25, (30000, 62500))]:
            x = torch.arange(100 * s * 2 * n).reshape(100, s, 2, n, 1)
            for k, count in enumerate(total):
                target, ref = pairs(x, k)
                self.assertEqual(len(target), count)
                self.assertTrue(torch.all(target // (s * 2 * n) == ref // (s * 2 * n)))
                self.assertTrue(torch.all(target // n % 2 == k))
                self.assertTrue(torch.all(ref // n % 2 == 0))
                self.assertTrue(torch.all(target != ref))

    def test_format(self):
        with TemporaryDirectory() as folder:
            p = Path(folder) / "sample.txt"
            p.write_text("header\n1 2 3 4 5\n2 2 3 4 5\n3 2 3 4 5\n4 3 4 4 5\n")
            for ms in (True, False):
                a = read(p, ms)
                self.assertEqual(a[0].tolist(), [1, 2, 3, 4] if ms else [1, 2, 5, 3])
                for paper in (True, False):
                    z = features(a, paper)
                    self.assertEqual(z.shape, (11, 512))
                    self.assertTrue(torch.isfinite(z).all())

    def test_scores(self):
        self.assertEqual(eer([1, -1], [2, -2]), 0)
        self.assertEqual(eer([1, -1], [-2, 2]), 1)
        self.assertEqual(eer([1, -1], [1, 1]), 0.5)
