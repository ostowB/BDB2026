import unittest

import numpy as np
import pandas as pd

from combine.compare import (BASIC, CONTRASTS, DRILLS, SETS, choose_penalty, contrasts,
                             design, evaluate, metrics, ridge)
from ber.score import MODELS, TERMS


def sample(ids, seed, slope=0.0):
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame([(i, r) for i in ids for r in MODELS], columns=["nfl_id", "route_ran"])
    for col in DRILLS + TERMS + ["BER", "RSCR"]:
        frame[col] = rng.normal(size=len(frame))
    frame["group"] = frame.nfl_id % 5
    frame["n_plays"] = rng.integers(2, 60, len(frame))
    frame["variance"] = 3.0
    frame["actual"] = slope * frame.BER + rng.normal(scale=0.2, size=len(frame))
    return frame


class CombineTests(unittest.TestCase):
    def test_every_contrast_names_a_model(self):
        for pair in CONTRASTS:
            self.assertTrue(set(pair) <= set(SETS))

    def test_infinite_penalty_is_the_route_average(self):
        train, held = sample(range(40), 1), sample(range(40, 50), 2)
        train["n_plays"] = 20
        pred = ridge(train, held, BASIC, False, [np.inf])[0]
        expected = held.route_ran.map(train.groupby("route_ran").actual.mean())
        np.testing.assert_allclose(pred, expected)

    def test_held_out_outcomes_cannot_change_predictions(self):
        train, held = sample(range(40), 1, 0.5), sample(range(40, 50), 2)
        first, chosen = evaluate(train, held)
        second, again = evaluate(train, held.assign(actual=99.0, variance=50.0))
        self.assertEqual(chosen, again)
        np.testing.assert_allclose(first[list(SETS)], second[list(SETS)])

    def test_imputation_and_scaling_use_training_rows(self):
        train, held = sample(range(40), 1), sample(range(40, 50), 2)
        train.loc[:5, "forty"] = np.nan
        held.loc[0, "forty"] = np.nan
        weight = np.ones(len(train))
        a, b = design(train, held, BASIC, False, weight)
        c, d = design(train, held.assign(combine_weight=held.combine_weight + 100),
                      BASIC, False, weight)
        self.assertTrue(np.isfinite(a).all() and np.isfinite(b).all())
        np.testing.assert_allclose(a, c)
        np.testing.assert_allclose(b[:, :2], d[:, :2])
        self.assertTrue((d[:, 2] > b[:, 2]).all())

    def test_route_slopes_use_only_that_routes_measurements(self):
        train, held = sample(range(40), 1), sample(range(40, 50), 2)
        _, x = design(train, held, TERMS, True, np.ones(len(train)))
        self.assertEqual(x.shape[1], sum(len(m["terms"]) for m in MODELS.values()))
        for route, model in MODELS.items():
            used = (x[held.route_ran.eq(route)] != 0).any(axis=0).sum()
            self.assertEqual(used, len(model["terms"]))

    def test_finds_a_real_signal_and_reports_its_direction(self):
        train, held = sample(range(60), 1, 0.5), sample(range(60, 80), 2, 0.5)
        self.assertTrue(np.isfinite(choose_penalty(train, ["BER"], False)))
        frame, _ = evaluate(train, held)
        table = pd.DataFrame(contrasts(frame, "x", np.random.default_rng(1)))
        gain = table.set_index(["model", "baseline"]).loc[("combine + ber", "combine")]
        self.assertGreater(gain.low, 0)
        scores = pd.DataFrame(metrics(frame, "x")).set_index("model")
        self.assertAlmostEqual(scores.mae["combine"] - scores.mae["combine + ber"],
                               gain.mae_reduction)
        self.assertEqual(scores.skill_vs_route_average["route average"], 0)


if __name__ == "__main__":
    unittest.main()
