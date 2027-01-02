import unittest
from unittest.mock import patch

import numpy as np

try:
    from rscr import calc_rscr
except FileNotFoundError as error:
    raise unittest.SkipTest(f"RSCR needs the competition CSVs: {error}")


def profiles(out_frames):
    """Out drifts away from Go and Hitch at a steady rate for out_frames frames."""
    def path(frames, drift):
        steps = np.arange(frames, dtype=float)
        return np.column_stack((steps, drift * steps))

    def motion(frames, drift):
        steps = np.arange(frames, dtype=float)
        return np.column_stack((drift * steps, steps, drift * steps))

    shapes = {"GO": (70, 0.), "HITCH": (25, .1), "OUT": (out_frames, .5)}
    paths = {route: path(*shape) for route, shape in shapes.items()}
    motions = {route: [motion(*shape)] for route, shape in shapes.items()}
    return paths, motions


def distances(out_frames):
    with patch.object(calc_rscr, "route_profiles", return_value=profiles(out_frames)):
        return {(a, b): values for a, b, *values in calc_rscr.pair_distances(None)}


class OutWindowTests(unittest.TestCase):
    def test_longer_out_stem_does_not_change_out_distances(self):
        short, long = distances(12), distances(20)
        for pair in (("GO", "OUT"), ("HITCH", "OUT")):
            np.testing.assert_allclose(short[pair], long[pair])

    def test_pairs_without_an_out_keep_the_full_overlap(self):
        position, _, _ = distances(12)["GO", "HITCH"]
        self.assertAlmostEqual(position, .1 * np.arange(25).mean())

    def test_every_usable_out_attempt_covers_the_window(self):
        attempts = calc_rscr.df_stems
        for row in attempts[attempts.route_ran.eq("OUT")].itertuples():
            path, motion = calc_rscr.stem_profile(row)
            self.assertGreaterEqual(len(path), calc_rscr.OUT_WINDOW_FRAMES)
            if motion is not None:
                self.assertGreaterEqual(len(motion), calc_rscr.OUT_WINDOW_FRAMES)


if __name__ == "__main__":
    unittest.main()
