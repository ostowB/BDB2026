"""Weighted least squares with receiver-clustered uncertainty. No data loading."""
import numpy as np
import pandas as pd
from scipy.stats import t as student

from ber.analysis import CONTROLS
from ber.score import KEY

COVER = "team_coverage_type"
Y = "adjusted_separation"
RATINGS = ["BER", "RSCR"]


def scaling(train):
    """Training mean and SD within route, one vote per receiver-route."""
    ratings = train.drop_duplicates(KEY)
    controls = train.drop_duplicates("nfl_id")[CONTROLS]
    return dict(mean=ratings.groupby("route_ran")[RATINGS].mean(),
                sd=ratings.groupby("route_ran")[RATINGS].std(),
                control_mean=controls.mean(), control_sd=controls.std())


def prepare(frame, scale):
    """Center ratings before multiplying. Fill missing drills with training means."""
    data = frame.reset_index(drop=True).copy()
    for name, short in zip(RATINGS, ["b", "r"]):
        data[short] = ((data[name] - data.route_ran.map(scale["mean"][name]))
                       / data.route_ran.map(scale["sd"][name]))
    data["br"] = data.b * data.r
    data[CONTROLS] = ((data[CONTROLS].fillna(scale["control_mean"])
                       - scale["control_mean"]) / scale["control_sd"])
    if not np.isfinite(data[["b", "r", "br", *CONTROLS, Y]]).all().all():
        raise ValueError("Missing ratings or outcomes")
    return data


def design(data, terms, controls=True):
    """Terms plus intercept, route, season, coverage and athletic controls."""
    parts = [terms.reset_index(drop=True), pd.Series(1., index=data.index, name="intercept")]
    for column in ["route_ran", "season", COVER]:
        parts.append(pd.get_dummies(data[column], prefix=column, drop_first=True, dtype=float))
    if controls:
        parts.append(data[CONTROLS])
    return pd.concat(parts, axis=1)


class ClusterFit:
    """Least squares with CR1 receiver-clustered covariance and G - 1 degrees of freedom."""

    def __init__(self, x, y, ids, weights=None):
        self.names = list(x.columns)
        root = np.ones(len(x)) if weights is None else np.sqrt(np.asarray(weights, float))
        self.x = x.to_numpy(float) * root[:, None]
        self.y = np.asarray(y, float) * root
        if np.linalg.matrix_rank(self.x) < self.x.shape[1]:
            raise ValueError("Design is rank deficient")
        self.codes, labels = pd.factorize(np.asarray(ids))
        self.clusters, self.n = len(labels), len(x)
        # Sorted rows make each cluster's score one reduceat block.
        order = np.argsort(self.codes, kind="stable")
        self.x, self.y, self.codes = self.x[order], self.y[order], self.codes[order]
        self.starts = np.flatnonzero(np.r_[True, np.diff(self.codes) > 0])
        self.bread = np.linalg.inv(self.x.T @ self.x)
        self.dof = self.clusters - 1
        self.beta, self.cov = self.solve(self.y)

    def solve(self, y):
        beta = self.bread @ (self.x.T @ y)
        scores = np.add.reduceat(self.x * (y - self.x @ beta)[:, None], self.starts)
        k = self.x.shape[1]
        correction = self.clusters / self.dof * (self.n - 1) / (self.n - k)
        return beta, correction * self.bread @ (scores.T @ scores) @ self.bread

    def contrast(self, weights):
        """Estimate and 95% interval for a combination such as {"b": 1, "br": -1}."""
        vector = np.zeros(len(self.names))
        for name, value in weights.items():
            vector[self.names.index(name)] = value
        estimate = vector @ self.beta
        error = np.sqrt(vector @ self.cov @ vector)
        width = student.ppf(.975, self.dof) * error
        return dict(estimate=estimate, low=estimate - width, high=estimate + width, se=error)

    def wild_p(self, rows, draws=4999, seed=431):
        """Joint test that every contrast is zero.

        Flip restricted residuals by whole receiver. Ordinary clustered Wald tests
        reject too often with this few receivers, especially for several terms.
        """
        restriction = np.zeros((len(rows), len(self.names)))
        for i, row in enumerate(rows):
            for name, value in row.items():
                restriction[i, self.names.index(name)] = value

        def wald(beta, cov):
            gap = restriction @ beta
            return gap @ np.linalg.solve(restriction @ cov @ restriction.T, gap)

        middle = restriction @ self.bread @ restriction.T
        null = self.beta - self.bread @ restriction.T @ np.linalg.solve(
            middle, restriction @ self.beta)
        fitted = self.x @ null
        residual = self.y - fitted
        random = np.random.default_rng(seed)
        observed, extreme = wald(self.beta, self.cov), 0
        for _ in range(draws):
            signs = random.choice([-1., 1.], size=self.clusters)[self.codes]
            extreme += wald(*self.solve(fitted + residual * signs)) >= observed
        return (extreme + 1) / (draws + 1)
