"""RSCR must not change when a receiver waits before starting a drill."""
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

DATA = Path("nfl-big-data-bowl-2027")


def make_attempt(waiting_frames, moving_frames=12):
    """Build a straight Go that stands still, then accelerates downfield."""
    moving_speed = np.arange(1, moving_frames + 1, dtype=float)  # yd/s
    speed = np.concatenate((np.zeros(waiting_frames), moving_speed))
    frames = len(speed)
    start = np.datetime64("2026-03-01T12:00:00.000")
    return SimpleNamespace(
        route_ran="GO",
        x=20 + np.cumsum(speed) * 0.1,
        y=np.full(frames, 5.0),
        s=speed,
        a=np.where(speed > 0, 10.0, 0.0),
        dir=np.full(frames, 90.0),
        time=start + np.arange(frames) * np.timedelta64(100, "ms"),
    )


# Importing the ratings module reads the competition CSVs.
@unittest.skipUnless(DATA.exists(), "competition CSVs are not available")
class MovementOnsetTests(unittest.TestCase):
    def test_late_start_has_no_position_distance(self):
        from rscr.calc_rscr import position_distance, stem_profile

        prompt_path, _ = stem_profile(make_attempt(waiting_frames=0))
        late_path, _ = stem_profile(make_attempt(waiting_frames=13))
        self.assertEqual(len(late_path), len(prompt_path))
        self.assertAlmostEqual(position_distance(prompt_path, late_path), 0)

    def test_position_and_motion_share_their_first_frame(self):
        from rscr.calc_rscr import stem_profile

        path, motion = stem_profile(make_attempt(waiting_frames=5))
        self.assertEqual(len(path), len(motion))
        np.testing.assert_allclose(path[0], [0, 0])

    def test_attempt_without_movement_keeps_its_path(self):
        from rscr.calc_rscr import stem_profile

        path, motion = stem_profile(make_attempt(waiting_frames=6, moving_frames=0))
        self.assertEqual(len(path), 6)
        self.assertIsNone(motion)


if __name__ == "__main__":
    unittest.main()
