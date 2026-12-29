"""Compare grouped GLS to direct covariance inversion on small data."""
import unittest

import numpy as np
import pandas as pd

from separation.ber.fit import mixed


class MixedTest(unittest.TestCase):
    def test_dense_reference(self):
        rng = np.random.default_rng(156)
        wr = np.repeat(np.arange(15), 6)
        game = np.tile([1,1,2,2,2,3],15)
        x = np.column_stack([np.ones(len(wr)),rng.normal(size=15)[wr],rng.normal(size=len(wr))])
        y = x @ [1,2,3] + rng.normal(size=15)[wr] + rng.normal(size=(15,4))[wr,game] + rng.normal(size=len(wr))
        rows = pd.DataFrame(dict(nfl_id=wr,game_id=game,adjusted_separation=y))
        b, cov, (a,g,e) = mixed(rows,x)
        same = wr[:,None] == wr
        v = a*same + g*(same & (game[:,None] == game)) + e*np.eye(len(y))

        def dense(mask):
            w = np.linalg.solve(v[np.ix_(mask,mask)],x[mask]).T
            return np.linalg.solve(w@x[mask],w@y[mask])

        np.testing.assert_allclose(b,dense(wr>=0),atol=1e-9)
        leave = np.array([dense(wr!=i) for i in range(15)])
        np.testing.assert_allclose(cov,np.cov(leave.T,ddof=0)*14,atol=1e-9)


class RatingTests(unittest.TestCase):
    def test_sharpness(self):
        from separation.ber.features import sharpness
        self.assertAlmostEqual(sharpness([0, 2, 2], [0, 0, 2], 1, 1), 90)
        self.assertAlmostEqual(sharpness([0, 2, 4], [0, 0, 0], 1, 1), 0)

    def test_frozen_reference(self):
        from separation.ber.score import MODELS, predict
        for model in MODELS.values():
            frame = pd.DataFrame([model["mean"]], columns=model["terms"])
            self.assertAlmostEqual(predict(frame, model).BER.iloc[0], 100)

    def test_screen_keeps_raw_and_recalculates_remaining_trial(self):
        from separation.ber.score import MODELS, TERMS, aggregate
        model = MODELS["OUT"]
        row = dict.fromkeys(TERMS, 0.)
        row.update(zip(model["terms"], model["mean"]))
        row["speed_retention_%"] = row.pop("speed_retention")
        row.update(nfl_id=1, route_ran="OUT", draft_year=2023, angular_velo=-50.,
                   break_duration=1.5, peak_break_speed=4.)
        bad = dict(row, angular_speed=450., peak_break_speed=.5)
        result = aggregate(pd.DataFrame([row, bad, dict(bad, nfl_id=2)])).set_index("nfl_id")
        self.assertEqual(result.loc[1, "ber_status"], "Rescored")
        self.assertAlmostEqual(result.loc[1, "BER_screened"], 100)
        self.assertNotEqual(result.loc[1, "BER"], result.loc[1, "BER_screened"])
        self.assertTrue(pd.isna(result.loc[2, "BER_screened"]))
        self.assertAlmostEqual(result.loc[1, "ber_predicted_yards"], model["intercept"])
        self.assertNotEqual(result.loc[1, "ber_predicted_yards_raw"], model["intercept"])
        self.assertTrue(pd.isna(result.loc[2, "ber_predicted_yards"]))

    def test_screen_boundary_and_missing(self):
        from separation.ber.score import eligible
        pred = pd.DataFrame(dict(BER=[100, 110, np.nan, 90],
                                 ber_max_abs_z=[4, 4.001, 0, np.nan]))
        self.assertEqual(eligible(pred).tolist(), [True, False, False, False])

    def test_unequal_repeats_preserve_receiver_weights(self):
        from separation.ber.validate import report
        from separation.ber.reliability import calibration
        base = pd.DataFrame(dict(nfl_id=[1, 2, 3], route_ran="OUT", seed=43,
                                 BER=[88, 99, 115], actual=[0., 2., 1.],
                                 ber_predicted_yards=[0., 1., 3.]))
        repeated = pd.concat([base, base.iloc[[0, 1]].assign(seed=97)])
        np.testing.assert_allclose(report(base)[["r", "mae", "rmse"]],
                                   report(repeated)[["r", "mae", "rmse"]])
        self.assertAlmostEqual(report(base).r.iloc[0], base.actual.corr(base.ber_predicted_yards))
        for key in ["per15", "yard_slope"]:
            self.assertAlmostEqual(calibration(base, "test", "OUT")[key],
                                   calibration(repeated, "test", "OUT")[key])
