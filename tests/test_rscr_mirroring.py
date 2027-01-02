from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

DATA = Path("nfl-big-data-bowl-2027/combine_tracking.csv")


@unittest.skipUnless(DATA.exists(), "Importing RSCR requires the competition CSVs")
class MirroringTests(unittest.TestCase):
    def attempt(self, drill_name, start_y, outside):
        """Build a straight run drifting 0.3 yards per frame toward the outside."""
        frames = np.arange(10)
        vx, vy = 6., outside * 3.
        start = np.datetime64("2025-01-01T00:00:00.000")
        return SimpleNamespace(
            drill_name=drill_name, route_ran="GO",
            time=[str(start + np.timedelta64(100 * int(i), "ms")) for i in frames],
            x=list(10 + .1 * vx * frames), y=list(start_y + .1 * vy * frames),
            s=[float(np.hypot(vx, vy))] * 10, a=[1.] * 10,
            dir=[float(np.degrees(np.arctan2(vx, vy)) % 360)] * 10,
        )

    def test_mirrored_runs_have_identical_profiles(self):
        from rscr.calc_rscr import stem_profile

        left_path, left_motion = stem_profile(self.attempt("GO_ROUTE_LEFT", 44., 1))
        right_path, right_motion = stem_profile(self.attempt("GO_ROUTE_RIGHT", 9.3, -1))
        np.testing.assert_allclose(left_path, right_path, atol=1e-9)
        np.testing.assert_allclose(left_motion, right_motion, atol=1e-9)
        self.assertAlmostEqual(left_path[-1, 1], 2.7)
        np.testing.assert_allclose(left_motion[:, 2], 3.)

    def test_unknown_side_fails(self):
        from rscr.calc_rscr import outside_sign

        with self.assertRaises(ValueError):
            outside_sign("GO_ROUTE")


if __name__ == "__main__":
    unittest.main()
