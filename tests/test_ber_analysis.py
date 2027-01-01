import unittest

import numpy as np
import pandas as pd

from separation.ber.analysis import CONTROLS, TERMS, attach_rscr, summarize_routes, training_pairs


class AnalysisTests(unittest.TestCase):
    def test_rscr_preserves_plays_and_missing_scores(self):
        frame = pd.DataFrame({"nfl_id": [1, 1, 2], "BER": [90., 90., 110.]})
        ratings = pd.DataFrame({"nfl_id": [1], "RSCR": [2.]})
        result = attach_rscr(frame, ratings)
        np.testing.assert_allclose(result.BER_x_RSCR, [180., 180., np.nan])
        self.assertTrue(attach_rscr(frame).RSCR.isna().all())
        with self.assertRaises(pd.errors.MergeError):
            attach_rscr(frame, pd.concat([ratings, ratings]))

    def test_route_specific_rscr(self):
        frame = pd.DataFrame({"nfl_id": [1, 1, 1], "route_ran": ["OUT", "SLANT", "HITCH"],
                              "BER": [90., 100., 110.]})
        scores = frame.iloc[:2][["nfl_id", "route_ran"]].assign(RSCR=[2., -1.])
        result = attach_rscr(frame, scores)
        np.testing.assert_allclose(result.BER_x_RSCR, [180., -100., np.nan])
        with self.assertRaises(pd.errors.MergeError):
            attach_rscr(frame, pd.concat([scores, scores]))

    def test_pair_matching_and_exclusion(self):
        plays = pd.DataFrame(dict(nfl_id=[1, 2], game_id=10, play_id=[1, 2],
                                  route_ran="OUT", team_coverage_type="COVER_1_MAN",
                                  separation_at_pass_forward=4., expected_separation=2.,
                                  adjusted_separation=2.))
        held = pd.concat([plays.iloc[:1]]*2, ignore_index=True).assign(
            seed=[43, 97], fold=[1, 2], BER=[90., 110.], adjusted_separation=[.1, .5])
        ratings = held[["nfl_id", "route_ran", "seed", "fold", "BER"]].assign(
            ber_predicted_yards=[-.1, .1], ber_max_abs_z=1., actual=[.1, .5])
        frame = training_pairs(plays, held, ratings)
        self.assertEqual(frame.nfl_id.tolist(), [1])
        self.assertEqual(frame.BER.item(), 100.)
        self.assertAlmostEqual(frame.adjusted_separation.item(), .3)
        self.assertAlmostEqual(frame.expected_separation.item(), 3.7)
        self.assertEqual(training_pairs(plays, held[:1], ratings[:1]).BER.item(), 90.)
        with self.assertRaises(ValueError):
            training_pairs(plays, held, ratings.assign(actual=9.))
        with self.assertRaises(ValueError):
            training_pairs(plays, pd.concat([held, held]), ratings)

    def test_summary_uses_unique_games_and_one_row_per_receiver_route(self):
        rng = np.random.default_rng(42)
        frame = pd.DataFrame(dict.fromkeys([*CONTROLS, *TERMS], 1.), index=range(48))
        frame = frame.assign(
            nfl_id=np.repeat(np.arange(8), 6), split="train", route_ran="OUT",
            display_name="WR", draft_year=2023, game_id=np.tile([1, 1, 1, 2, 2, 2], 8),
            play_id=np.arange(48), BER=100., RSCR=np.nan, BER_x_RSCR=np.nan,
            ber_predicted_yards=0., ber_source="out_of_fold", ber_repeats=2,
            usable_attempts=1, break_duration=1., angular_velo=-50.,
            expected_separation=3., adjusted_separation=rng.normal(size=48))
        frame["separation_at_pass_forward"] = 3 + frame.adjusted_separation
        frame.loc[frame.nfl_id.eq(7), "split"] = "validation"
        result = summarize_routes(frame)
        self.assertEqual(len(result), 8)
        self.assertTrue(result.n_games.eq(2).all())
        self.assertTrue(result.n_plays.eq(6).all())
        self.assertTrue(result.RSCR.isna().all())
        np.testing.assert_allclose(result.avg_adjusted_separation,
                                   frame.groupby("nfl_id").adjusted_separation.mean())
        self.assertNotIn("eb_estimate", result)
        self.assertNotIn("eb_reliability", result)
        frame.loc[0, "BER"] = 120.
        with self.assertRaises(ValueError):
            summarize_routes(frame)
