import unittest

import pandas as pd
from catboost import CatBoostRegressor

from separation import model as es


class TestSeparation(unittest.TestCase):
    def test_overlap_rejected(self):
        rows = pd.DataFrame({"nfl_id": [1, 2, 3]})
        with self.assertRaises(ValueError):
            es.training_rows(rows, [1], [2], [1, 3])

    def test_shared_play_removed_only_in_same_game(self):
        rows = pd.DataFrame({"nfl_id": [1, 1, 2], "game_id": [1, 2, 1],
                             "play_id": [10, 10, 10]})
        kept = es.exclude_shared(rows.iloc[:2], rows.iloc[2:])
        self.assertEqual(kept.game_id.tolist(), [2])

    @unittest.skipUnless((es.OUTPUT / "training_only.cbm").exists(), "Run python expected_separation.py first")
    def test_saved_predictions(self):
        from data_prep import df_plays, train_ids, val_ids, test_ids

        frame = es.training_rows(df_plays, train_ids, val_ids, test_ids)
        out = pd.read_csv(es.OUTPUT / "train_oof.csv")
        keys = es.PLAY + ["nfl_id"]
        self.assertEqual(set(out.nfl_id), set(train_ids))
        self.assertEqual(len(out), len(frame))
        self.assertFalse(out.duplicated(keys).any())
        self.assertEqual(out.fold.nunique(), 5)
        self.assertTrue(out.groupby("nfl_id").fold.nunique().eq(1).all())
        self.assertTrue((out[es.TARGET] - out.expected_separation
                         - out.adjusted_separation).abs().lt(1e-9).all())
        model = CatBoostRegressor().load_model(str(es.OUTPUT / "training_only.cbm"))
        self.assertEqual(model.feature_names_, es.FEATURES)
        self.assertEqual(model.tree_count_, 1000)
        for key, value in es.cat_model().get_params().items():
            if key in ("depth", "learning_rate", "l2_leaf_reg", "random_strength"):
                self.assertAlmostEqual(model.get_params()[key], value, places=5)
