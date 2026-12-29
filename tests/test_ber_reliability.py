import unittest

import numpy as np
import pandas as pd

from separation.ber.reliability import calibration, ranking


class ReliabilityTests(unittest.TestCase):
    def test_shared_shift_keeps_gap_and_rank(self):
        data = pd.DataFrame(dict(display_name=["a", "b"], route_ran="OUT",
                                 draft_year=2023, BER_screened=[125., 110.]))
        scores = np.array([[135., 120.], [115., 100.]])
        ratings, pairs, summary = ranking(data, scores)
        self.assertEqual(pairs.gap_low.item(), 15.)
        self.assertEqual(pairs.ahead.item(), 1.)
        self.assertEqual(ratings.top_quarter_frequency.tolist(), [1., 0.])
        self.assertAlmostEqual(summary["rho_median"], 1.)

    def test_repeated_folds_count_once_per_receiver(self):
        data = pd.DataFrame(dict(nfl_id=range(10), BER=100 + 15*np.arange(10),
                                 actual=.2*np.arange(10), ber_predicted_yards=.1*np.arange(10)))
        repeated = pd.concat([data.assign(seed=i) for i in [43, 97]])
        result = calibration(repeated, "development", "OUT")
        self.assertEqual(result["n"], 10)
        self.assertAlmostEqual(result["per15"], .2)
        self.assertAlmostEqual(result["yard_slope"], 2.)
