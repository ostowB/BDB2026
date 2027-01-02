import unittest
from pathlib import Path

import numpy as np
import pandas as pd

if not Path("nfl-big-data-bowl-2027/combine_tracking.csv").exists():
    raise unittest.SkipTest("RSCR loads the competition CSVs on import")

from rscr import reliability as check

INDEX = pd.MultiIndex.from_product([[1, 2, 3, 4], ["OUT"]], names=check.KEYS)


class ReliabilityTests(unittest.TestCase):
    def test_boundary_moves_without_losing_frames(self):
        segments = [[0, 1, 2], [3], [4, 5]]
        self.assertEqual(check.move_boundary(segments, 1), [[0, 1, 2, 3], [], [4, 5]])
        self.assertEqual(check.move_boundary(segments, -1), [[0, 1], [2, 3], [4, 5]])
        whole = [[0, 1, 2], [], []]
        self.assertEqual(check.move_boundary(whole, -1), whole)

    def test_unaltered_copy_gets_the_original_score(self):
        attempts = check.rated_attempts()
        receiver, route = check.rscr.ratings.RSCR.dropna().index[0]
        copy = attempts[attempts.nfl_id.eq(receiver)]
        score = check.score_copies(attempts, [(dict(nfl_id=receiver, route_ran=route), copy)])
        self.assertAlmostEqual(score.RSCR.item(), check.rscr.ratings.RSCR[receiver, route])

    def test_resampling_keeps_every_rated_receiver(self):
        pairs = check.capture_pairs(check.rated_attempts())
        draws = check.resample_training(pairs, 2, 1)
        self.assertEqual(len(draws.columns), check.rscr.ratings.RSCR.notna().sum())
        self.assertFalse(draws.isna().any().any())

    def test_shared_shift_keeps_ranks(self):
        ratings = pd.Series([2., 1., 0., -1.], index=INDEX)
        scores = pd.DataFrame([ratings + 5, ratings - 5], columns=INDEX)
        table, summary = check.ranking(ratings, scores)
        self.assertEqual(table.top_quarter_frequency.tolist(), [1., 0., 0., 0.])
        self.assertEqual(summary["median_rank_width"], 0.)
        self.assertAlmostEqual(summary["spearman_median"], 1.)

    def test_repeat_noise_follows_the_observed_gaps(self):
        ratings = pd.Series([2., 1., 0., -1.], index=INDEX)
        repeats = pd.DataFrame(dict(nfl_id=[1, 2], route_ran="OUT", gap=[.5, -.5]))
        moved = check.rerun_scores(ratings, repeats, draws=50) - ratings
        np.testing.assert_allclose(moved.abs(), .5)

    def test_bad_recordings_leave_the_clean_summary(self):
        repeats = pd.DataFrame(dict(nfl_id=[1, 2], route_ran="OUT", first=[0., 0.],
                                    last=[1., 9.], gap=[1., 9.]))
        measured = pd.DataFrame(dict(nfl_id=[1, 2, 2], route_ran="OUT",
                                     no_break=[False, True, False], slow_break=False))
        table = check.repeat_summary(check.mark_bad(repeats, measured), {"OUT": 1.})
        gaps = table.set_index("sample").median_gap
        self.assertEqual(gaps["every repeat"], 5.)
        self.assertEqual(gaps["clean OUT"], 1.)

    def test_alpha_is_one_for_matching_columns(self):
        table = pd.DataFrame({"a": [1., 2., 4.], "b": [1., 2., 4.]})
        self.assertAlmostEqual(check.alpha(table), 1.)


if __name__ == "__main__":
    unittest.main()
