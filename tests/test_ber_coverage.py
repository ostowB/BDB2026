import unittest

import numpy as np
import pandas as pd

from separation.ber.coverage.__main__ import collapse, paired, slopes


class CoverageTests(unittest.TestCase):
    def test_same_players_same_plays(self):
        rows = []
        for seed in [43, 97]:
            for i, label in enumerate(["COVER_1_MAN", "COVER_2_ZONE", "PREVENT"]):
                rows.append((1, "OUT", 1, i, label, seed, 90 if seed == 43 else 110, i))
        rows.append((2, "OUT", 1, 3, "COVER_0_MAN", 43, 120, 3))
        plays = collapse(pd.DataFrame(rows, columns=[
            "nfl_id", "route_ran", "game_id", "play_id", "team_coverage_type",
            "seed", "BER", "adjusted_separation"]))
        self.assertEqual(len(plays), 4)
        data = paired(plays, 1)
        self.assertEqual(data.nfl_id.tolist(), [1])
        self.assertEqual(data.BER.item(), 100)
        self.assertEqual(data.gap.item(), -1)
        self.assertTrue(paired(plays, 2).empty)

    def test_paired_difference_and_bootstrap_counts(self):
        x = np.array([-1., 0., 1.])
        man = np.array([0., .3, .6])
        zone = np.array([0., .5, 1.])
        w = np.array([[1, 1, 1], [1, 2, 0], [0, 0, 0]])
        np.testing.assert_allclose(slopes(x, man-zone, w), [-.2, -.2, np.nan])
