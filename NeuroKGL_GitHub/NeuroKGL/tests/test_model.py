import csv
import unittest
import numpy as np
from neurokgl.graph import CACHE, build
from neurokgl.features import clinical, image, interaction, odds, prob
from neurokgl.anchor import foundation, head
from run import synthetic
from neurokgl.model import FIELDS


class ModelChecks(unittest.TestCase):
    def test_weights(self):
        weights = build()
        with (CACHE/'region_weights.csv').open(encoding='utf-8') as f:
            for row in csv.DictReader(f):
                for branch in ('AB', 'B', 'Graph', 'RAG', 'Hybrid'):
                    actual = weights[branch][int(row['i']), int(row['j'])]
                    target = row['V10_AB' if branch == 'AB' else branch]
                    if target:
                        self.assertAlmostEqual(actual, float(target), places=6)
        self.assertEqual(weights['AB'][2].sum(), 0)

    def test_neutral_and_inverse(self):
        h = np.arange(14).reshape(2, 7) / 10
        v = interaction(np.zeros((2, 12)), h, build()['AB'], True)
        self.assertEqual(v.shape, (2, 21))
        np.testing.assert_allclose(v[:, :7], h)
        np.testing.assert_allclose(v[:, 7:14], 0)
        p = np.array([[.3, .1, .6], [.2, .5, .3]])
        np.testing.assert_allclose(prob(odds(p)), p)

    def test_fold_isolation(self):
        x = synthetic()[FIELDS]
        tr = np.arange(72)
        a = clinical(x, tr)
        x.iloc[72:] = 300
        for before, after in zip(a, clinical(x, tr)):
            np.testing.assert_allclose(before[tr], after[tr])
        raw = np.arange(630, dtype=float).reshape(-1, 7)
        g = np.arange(90) % 2
        before = image(raw, g, tr)
        raw[72:] *= 10
        np.testing.assert_allclose(before[tr], image(raw, g, tr)[tr])

    def test_anchor(self):
        data = synthetic()
        y = data.label.to_numpy()
        tr, te = np.arange(72), np.arange(72, 90)
        u = foundation(data[FIELDS], y, tr, te, 1, 11)[1]
        self.assertEqual(u.shape, (90, 26))
        p = head(u, y, tr, te)[0]
        np.testing.assert_allclose(p.sum(axis=1), 1.0)
