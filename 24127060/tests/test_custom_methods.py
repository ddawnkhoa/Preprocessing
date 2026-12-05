"""Regression checks for the custom implementations."""

import unittest
from collections import Counter

import numpy as np

from src.phillips_perron import phillips_perron
from src.skipgram import mean_document_vector, train_skipgram
from src.word_cloud import draw_word_cloud


class PhillipsPerronTests(unittest.TestCase):
    def test_against_reference_statistics(self):
        # Reference PP Z-tau statistics, intercept and automatic Bartlett bandwidth.
        rng = np.random.default_rng(2026)
        series = [
            rng.normal(size=250),
            np.cumsum(rng.normal(size=250)),
            2 + np.sin(np.arange(250) / 11) + rng.normal(size=250),
        ]
        expected = [
            (-14.174099160066731, 1.9799131117499047e-26),
            (-2.3800516797015163, 0.1474460076923777),
            (-14.231756852891388, 1.5920999146749114e-26),
        ]
        for values, (statistic, pvalue) in zip(series, expected):
            result = phillips_perron(values)
            self.assertAlmostEqual(result["statistic"], statistic, places=9)
            self.assertTrue(np.isclose(result["pvalue"], pvalue, rtol=1e-6, atol=0))
            self.assertEqual(result["bandwidth"], 16)

    def test_invalid_input(self):
        for values in ([1] * 5, [1] * 250, [1, np.nan] * 125):
            with self.assertRaises(ValueError):
                phillips_perron(values)


class WordCloudTests(unittest.TestCase):
    def test_placements_do_not_overlap(self):
        frequencies = Counter({f"word{i}": 100 - i for i in range(50)})
        _, boxes, omitted = draw_word_cloud(frequencies, seed=42)
        self.assertEqual(len(boxes) + len(omitted), 50)
        for index, a in enumerate(boxes):
            for b in boxes[index + 1:]:
                separate = a[3] <= b[1] or b[3] <= a[1] or a[4] <= b[2] or b[4] <= a[2]
                self.assertTrue(separate, (a, b))


class SkipGramTests(unittest.TestCase):
    def test_training_and_unknown_vector(self):
        corpus = ["good film good excellent film", "bad film bad terrible film"] * 500
        words, vectors, losses, count = train_skipgram(corpus, epochs=3, batch_size=256)
        self.assertGreater(count, 0)
        self.assertEqual(vectors.shape, (5, 50))
        self.assertLess(losses[-1], losses[0])
        np.testing.assert_array_equal(mean_document_vector("unknown", words, vectors), np.zeros(50))


if __name__ == "__main__":
    unittest.main()
