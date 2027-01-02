import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

HAS_DATA = Path("nfl-big-data-bowl-2027").is_dir()


@unittest.skipUnless(HAS_DATA, "Importing calc_rscr loads the competition CSVs")
class ShortStemTest(unittest.TestCase):
    def profiles(self, lengths):
        """Build profiles for (route, moving frame count) attempts."""
        from rscr import calc_rscr

        group = pd.DataFrame(lengths, columns=["route_ran", "frames"])

        def profile(row):
            path = np.zeros((row.frames + 2, 2))
            motion = np.zeros((row.frames, 3)) if row.frames else None
            return path, motion

        with patch.object(calc_rscr, "stem_profile", profile):
            return calc_rscr.route_profiles(group)

    def test_short_route_is_withheld(self):
        paths, motions = self.profiles([("SLANT", 4), ("OUT", 15), ("HITCH", 0)])
        self.assertEqual(set(paths), {"OUT"})
        self.assertEqual(set(motions), {"OUT"})

    def test_minimum_is_inclusive(self):
        paths, _ = self.profiles([("SLANT", 5)])
        self.assertEqual(set(paths), {"SLANT"})

    def test_short_repeat_does_not_truncate_longer_attempt(self):
        paths, motions = self.profiles([("SLANT", 3), ("SLANT", 7)])
        self.assertEqual(len(paths["SLANT"]), 9)
        self.assertEqual([len(m) for m in motions["SLANT"]], [7])

    def test_withheld_receivers_keep_blank_rows(self):
        from rscr.calc_rscr import ratings

        withheld = ratings[ratings.RSCR.isna()]
        self.assertTrue(withheld.rscr_pairs.eq(0).all())
        self.assertTrue(ratings.index.is_unique)


if __name__ == "__main__":
    unittest.main()
