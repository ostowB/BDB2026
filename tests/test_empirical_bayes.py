import unittest

import numpy as np
import pandas as pd

from separation.empirical_bayes.model import Y, estimate, fit, objective
from separation.empirical_bayes.validation import halves, compare, report


class EmpiricalBayesTests(unittest.TestCase):
    def setUp(self):
        self.data = pd.DataFrame(dict(nfl_id=[1,1,1,2,2,2,3,3,3,3],
                                      game_id=[1,1,2,3,4,4,1,1,2,3],
                                      route_ran="OUT", adjusted_separation=[1,3,5,4,0,2,0,-1,1,-2]))
        self.params = pd.DataFrame([dict(route_ran="OUT", receiver_var=.5,
                                        receiver_game_var=.2, play_var=2., route_mean=.3)])

    def test_reml_agrees_with_full_covariance(self):
        x = self.data
        person = x.nfl_id.to_numpy()
        game = x.game_id.to_numpy()
        same = person[:, None] == person
        y = x[Y].to_numpy()
        for t, g, e in [(.5,.2,2.), (0.,.6,1.), (.1,0.,3.)]:
            v = t*same + g*(same & (game[:, None] == game)) + e*np.eye(len(y))
            inv = np.linalg.inv(v)
            mu = (inv @ y).sum()/inv.sum()
            residual = y-mu
            expected = .5*(np.linalg.slogdet(v)[1]+np.log(inv.sum())+residual @ inv @ residual)
            np.testing.assert_allclose(objective(x)((t,g,e)), [expected, mu], atol=1e-10)

    def test_simple_case(self):
        rows = estimate(self.data, self.params.assign(receiver_game_var=0))
        w = rows.n_plays/(rows.n_plays+4)
        np.testing.assert_allclose(rows.reliability, w)
        np.testing.assert_allclose(rows.eb_estimate, .3 + w*(rows.raw_mean-.3))

    def test_boundary_and_game_clustering(self):
        out = estimate(self.data, self.params.assign(receiver_var=0))
        self.assertTrue(out.eb_estimate.eq(.3).all())
        group = self.data.iloc[:3]
        separated = estimate(group.assign(game_id=[1,2,3]), self.params)
        repeated = estimate(group, self.params)
        self.assertLess(repeated.reliability.iloc[0], separated.reliability.iloc[0])

    def test_no_future_impact(self):
        past, later = halves(self.data)
        a = compare(past, later, self.params)
        b = compare(past, later.assign(adjusted_separation=999), self.params)
        np.testing.assert_allclose(a.eb_estimate, b.eb_estimate)
        self.assertEqual(len(report(a)), 8)
        with self.assertRaises(ValueError):
            compare(past, past, self.params)

    def test_nonnegative_fit(self):
        self.assertTrue((fit(self.data).filter(like="_var") >= 0).all().all())
        with self.assertRaises(ValueError):
            fit(self.data.assign(game_id=1))
