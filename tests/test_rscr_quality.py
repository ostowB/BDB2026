import unittest

import numpy as np
import pandas as pd

from rscr.quality import has_usable_stem, usable_attempts


def attempt(route, angles, speeds):
    """Build a 10 Hz path from headings in degrees and speeds in yards/second."""
    steps = np.asarray(speeds) * 0.1
    radians = np.deg2rad(angles)
    return {
        "route_ran": route,
        "time": list(pd.date_range("2025-01-01", periods=len(angles), freq="100ms")),
        "x": list(np.cumsum(steps * np.sin(radians))),
        "y": list(np.cumsum(steps * np.cos(radians))),
        "s": list(speeds),
        "dir": list(angles),
    }


STRAIGHT = [90.0] * 30
OUT_CUT = [90.0] * 14 + [60.0, 30.0, 0.0] + [0.0] * 13


class RscrQualityTest(unittest.TestCase):
    def setUp(self):
        slow_cut = [7.0] * 13 + [0.5] * 5 + [7.0] * 12
        self.attempts = pd.DataFrame([
            attempt("OUT", OUT_CUT, [7.0] * 30),
            attempt("OUT", OUT_CUT, slow_cut),
            attempt("HITCH", STRAIGHT, [7.0] * 30),
            attempt("GO", STRAIGHT, [7.0] * 30),
        ])

    def test_each_attempt(self):
        kept = [has_usable_stem(row) for row in self.attempts.itertuples()]
        # Real cut, cut while standing still, no cut, and GO without a cut.
        self.assertEqual(kept, [True, False, False, True])

    def test_filter_keeps_rows_unchanged(self):
        result = usable_attempts(self.attempts)
        pd.testing.assert_frame_equal(result, self.attempts.loc[[0, 3]])


if __name__ == "__main__":
    unittest.main()
