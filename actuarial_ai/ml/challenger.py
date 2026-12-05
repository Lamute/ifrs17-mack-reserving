"""
ML challenger model: an independent, data-driven cross-check on the
classical chain-ladder ultimate, in the spirit of neural-network-augmented
reserving research (e.g. Wuthrich's neural-network chain ladder, DeepTriangle),
but implemented with gradient boosting so it trains reliably on the small
triangles typical of actuarial work, with no deep-learning dependency.

This is a CHALLENGER, not a replacement: use it to flag accident periods
where the classical and ML estimates diverge materially, for actuary review,
not as the certified reserve figure.
"""
from __future__ import annotations

import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor

from ..triangle import Triangle


def _build_training_data(triangle: Triangle):
    inc = triangle.incremental()
    cols = list(inc.columns)
    rows, targets = [], []
    for acc in inc.index:
        for dev_i, dev in enumerate(cols):
            val = inc.loc[acc, dev]
            if pd.isna(val):
                continue
            prior_cum = triangle.cumulative.loc[acc, cols[dev_i - 1]] if dev_i > 0 else 0.0
            rows.append({"accident_idx": list(inc.index).index(acc), "dev_idx": dev_i, "prior_cum": prior_cum})
            targets.append(val)
    return pd.DataFrame(rows), pd.Series(targets)


def challenger_ultimate(triangle: Triangle, random_state: int = 42) -> pd.DataFrame:
    """
    Fits a gradient boosting model on observed incremental losses and
    predicts the unobserved (future) triangle cells, rolling the projection
    forward cumulatively to produce an independent ultimate loss estimate
    per accident period.

    Returns a single-column DataFrame 'ultimate_ml' indexed by accident
    period; empty if the triangle has too few observed cells to fit on.
    """
    cum = triangle.cumulative.copy()
    cols = list(cum.columns)
    X, y = _build_training_data(triangle)

    if len(X) < 6:
        return pd.DataFrame({"ultimate_ml": pd.Series(dtype=float)})

    model = GradientBoostingRegressor(
        random_state=random_state, n_estimators=200, max_depth=2, learning_rate=0.05
    )
    model.fit(X[["accident_idx", "dev_idx", "prior_cum"]], y)

    projected = cum.copy()
    acc_index = list(cum.index)
    for dev_i in range(1, len(cols)):
        for acc_i, acc in enumerate(acc_index):
            dev = cols[dev_i]
            if pd.isna(projected.loc[acc, dev]):
                prior_cum = projected.loc[acc, cols[dev_i - 1]]
                feat = pd.DataFrame([{"accident_idx": acc_i, "dev_idx": dev_i, "prior_cum": prior_cum}])
                pred_inc = max(float(model.predict(feat)[0]), 0.0)
                projected.loc[acc, dev] = prior_cum + pred_inc

    return pd.DataFrame({"ultimate_ml": projected[cols[-1]]})
