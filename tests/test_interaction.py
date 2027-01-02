import unittest

import numpy as np
import pandas as pd

from ber.analysis import CONTROLS
from ber.coverage.__main__ import TYPES
from interaction.analysis import by_coverage, curvature, fit_main
from interaction.model import ClusterFit, prepare, scaling


def simulate(interaction=0., curve=0., receivers=60, plays=80, seed=1):
    """Plays with a known BER x RSCR effect and receiver-level noise."""
    random = np.random.default_rng(seed)
    wr = pd.DataFrame(random.normal(size=(receivers, 2 + len(CONTROLS))),
                      columns=["BER", "RSCR", *CONTROLS])
    wr["nfl_id"] = np.arange(receivers)
    wr["skill"] = random.normal(scale=.1, size=receivers)
    data = wr.loc[wr.index.repeat(plays)].reset_index(drop=True)
    n = len(data)
    data["route_ran"] = "OUT"
    data["season"] = random.choice([2023, 2024], n)
    data["team_coverage_type"] = random.choice(TYPES, n)
    data["adjusted_separation"] = (.1*data.BER + interaction*data.BER*data.RSCR
                                   + curve*data.RSCR**2 + data.skill + random.normal(size=n))
    data["BER"] = 100 + 15*data.BER
    return prepare(data, scaling(data))


class InteractionTests(unittest.TestCase):
    def test_recovers_known_interaction(self):
        found = fit_main(simulate(interaction=.3)).contrast({"br": 1})
        self.assertGreater(found["low"], 0)
        self.assertLess(abs(found["estimate"] - .3), .1)

    def test_centering_separates_product_from_rscr(self):
        data = simulate()
        self.assertGreater(abs((data.BER * data.RSCR).corr(data.RSCR)), .95)
        self.assertLess(abs(data.br.corr(data.r)), .5)

    def test_scaling_ignores_new_receivers_and_fills_with_training_means(self):
        train = pd.DataFrame(dict.fromkeys(CONTROLS, [1., 2., 3.])).assign(
            nfl_id=[1, 2, 3], route_ran="OUT", BER=[90., 100., 110.], RSCR=[-1., 0., 1.],
            adjusted_separation=0.)
        new = train.iloc[:1].assign(nfl_id=9, BER=120., RSCR=3., forty=np.nan)
        result = prepare(new, scaling(train)).iloc[0]
        self.assertEqual((result.b, result.r, result.br, result.forty), (2, 3, 6, 0))
        with self.assertRaises(ValueError):
            prepare(new.assign(RSCR=np.nan), scaling(train))

    def test_cluster_covariance_matches_direct_calculation(self):
        random = np.random.default_rng(4)
        ids = random.integers(12, size=200)
        x = pd.DataFrame({"one": 1., "a": random.normal(size=200)})
        y, w = random.normal(size=200), random.uniform(.5, 2, 200)
        fit = ClusterFit(x, y, ids, w)
        a = x.to_numpy()
        bread = np.linalg.inv(a.T @ (w[:, None]*a))
        beta = bread @ a.T @ (w*y)
        e = y - a @ beta
        meat = sum(np.outer(s, s) for s in
                   [(a[ids == g].T @ (w*e)[ids == g]) for g in np.unique(ids)])
        np.testing.assert_allclose(fit.beta, beta)
        np.testing.assert_allclose(fit.cov, 12/11*199/198 * bread @ meat @ bread)

    def test_wild_bootstrap_separates_null_from_effect(self):
        self.assertLess(fit_main(simulate(interaction=.3)).wild_p([{"br": 1}], 199), .05)
        p = [fit_main(simulate(receivers=20, plays=10, seed=s)).wild_p([{"br": 1}], 99)
             for s in range(60)]
        self.assertLess(np.mean(np.array(p) <= .05), .17)

    def test_curvature_detects_reversal(self):
        terms, tests, thirds = curvature(simulate(curve=-.3))
        self.assertLess(terms.high.iloc[0], 0)
        self.assertLess(tests["level"], .05)
        self.assertEqual(thirds.plays.sum(), 4800)

    def test_coverage_keeps_all_labels_and_withholds_prevent(self):
        table, _, families, _ = by_coverage(simulate())
        self.assertEqual(tuple(table.coverage), TYPES)
        self.assertTrue(table.set_index("coverage").estimate.isna().loc["PREVENT"])
        self.assertEqual(table.estimate.count(), 7)
        gap = families.set_index("family").estimate
        self.assertAlmostEqual(gap["man"] - gap["zone"], gap["man minus zone"])


if __name__ == "__main__":
    unittest.main()
