"""Checks on the RSCR calculation itself. Needs the local competition CSVs."""
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

if not Path("nfl-big-data-bowl-2027/combine_tracking.csv").exists():
    raise unittest.SkipTest("RSCR loads the competition CSVs on import")

from rscr import calc_rscr as rscr


class DistanceTests(unittest.TestCase):
    def test_path_distance_uses_only_the_shared_frames(self):
        first = np.array([[0., 0.], [1., 0.], [2., 0.]])
        second = np.array([[0., 0.], [4., 4.]])  # 3-4-5 triangle at frame one
        self.assertEqual(rscr.position_distance(first, second), 2.5)

    def test_motion_distance_averages_every_repeat_combination(self):
        still = np.zeros((3, 3))
        moved = np.tile([2., 3., 4.], (3, 1))
        acceleration, velocity = rscr.motion_distances([still], [still, moved])
        self.assertEqual((acceleration, velocity), (1., 2.5))

    def test_missing_motion_stays_missing(self):
        self.assertTrue(np.isnan(rscr.motion_distances([], [np.zeros((3, 3))])).all())


class StandardizationTests(unittest.TestCase):
    def test_only_training_receivers_set_the_scale(self):
        data = pd.DataFrame({"nfl_id": [1, 2, 3], "route_ran": "OUT"})
        for channel in rscr.CHANNELS:
            data[channel] = [1., 3., 100.]
        scores = rscr.standardize(data, ["route_ran"], [1, 2])
        np.testing.assert_allclose(scores.original, [-.5 ** .5, .5 ** .5, 98 / 2 ** .5])

    def test_no_training_variation_fails(self):
        data = pd.DataFrame({"nfl_id": [1, 2], "route_ran": "OUT"})
        for channel in rscr.CHANNELS:
            data[channel] = 1.
        with self.assertRaises(ValueError):
            rscr.standardize(data, ["route_ran"], [1, 2])


class PairTests(unittest.TestCase):
    def test_slant_comparisons_count_only_toward_slant(self):
        pairs = pd.DataFrame({"nfl_id": 1, "first": ["GO", "GO", "OUT"],
                              "second": ["OUT", "SLANT", "SLANT"]})
        for channel in rscr.CHANNELS:
            pairs[channel] = [1., 2., 4.]
        averages, counts = rscr.average_pairs(pairs)
        scores = averages.set_index("route_ran").original
        self.assertEqual(scores["OUT"], 1.)
        self.assertEqual(scores["SLANT"], 3.)
        self.assertEqual(counts[1, "SLANT"], 2)


class RatingTests(unittest.TestCase):
    def test_training_scores_are_centered_and_scaled_by_route(self):
        training = rscr.ratings[rscr.ratings.index.get_level_values("nfl_id").isin(rscr.train_ids)]
        scores = training.groupby("route_ran")[rscr.CHANNELS]
        np.testing.assert_allclose(scores.mean(), 0, atol=1e-9)
        np.testing.assert_allclose(scores.std(), 1)

    def test_rating_is_the_equal_weight_mean_of_three_channels(self):
        mean = rscr.ratings[rscr.CHANNELS].mean(axis=1, skipna=False)
        pd.testing.assert_series_equal(mean, rscr.ratings.RSCR, check_names=False)

    def test_identical_stems_beat_every_real_receiver(self):
        # Give one receiver the same stem on every route.
        attempts = rscr.df_stems[rscr.df_stems.nfl_id.isin(rscr.player_ids)]
        out = attempts[attempts.route_ran.eq("OUT")].iloc[:1]
        copies = pd.concat([out.assign(nfl_id=-1), out.assign(nfl_id=-1, route_ran="GO")])
        # Trim the Go copy to the Out's stem so the two match to the end.
        row = next(out.itertuples())
        stem = len(rscr.segment_route(row.dir, row.s, row.x, "OUT")[0])
        for field in ["time", "x", "y", "s", "a", "dis", "dir"]:
            copies[field] = [values if route == "OUT" else values[:stem]
                             for values, route in zip(copies[field], copies.route_ran)]
        scores = rscr.calculate_rscr(pd.concat([attempts, copies]),
                                     np.r_[rscr.player_ids, -1], rscr.train_ids).RSCR
        outs = scores.xs("OUT", level="route_ran")
        self.assertEqual(outs.idxmax(), -1)

    def test_receivers_outside_training_do_not_change_other_scores(self):
        kept = rscr.calculate_rscr(rscr.df_stems, rscr.train_ids, rscr.train_ids)
        pd.testing.assert_frame_equal(kept, rscr.ratings.loc[kept.index])


if __name__ == "__main__":
    unittest.main()
