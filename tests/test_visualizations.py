"""Checks for the figure helpers. Needs the competition files, like the other data tests."""
import unittest
from types import SimpleNamespace

import numpy as np

from data_prep import df_names, train_ids
from visualizations import charts, data


class FigureHelpers(unittest.TestCase):
    def test_only_training_receivers_are_shown(self):
        self.assertLessEqual(set(data.attempts().nfl_id), set(train_ids))
        names = df_names[df_names.display_name.isin(
            [charts.EXAMPLE, charts.LOW_RSCR, charts.HIGH_RSCR])]
        self.assertEqual(len(names), 3)
        self.assertLessEqual(set(names.nfl_id), set(train_ids))

    def test_paths_finish_toward_the_break(self):
        np.testing.assert_allclose(data.toward_break([5, 4, 2]), [0, 1, 3])
        np.testing.assert_allclose(data.toward_break([5, 6, 8]), [0, 1, 3])

    def test_onset_drops_standing_frames(self):
        row = SimpleNamespace(s=[0.1, 0.5, 1.2, 2.5, 3.0], x=[10, 10, 10.1, 10.3, 10.6],
                              dir=[90] * 5, route_ran="GO")
        seconds, depth, speed = data.from_onset(row)
        np.testing.assert_allclose(seconds, [0, 0.1, 0.2])
        np.testing.assert_allclose(depth, [0, 0.2, 0.5])
        self.assertEqual(speed[0], 1.2)


if __name__ == "__main__":
    unittest.main()
