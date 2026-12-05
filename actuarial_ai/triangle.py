"""
Triangle data structure for actuarial loss triangles.

A Triangle holds cumulative paid (or incurred) losses indexed by accident
period (rows) and development period (columns). Unobserved future cells
are represented as NaN.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


class Triangle:
    def __init__(self, cumulative: pd.DataFrame, premium: "pd.Series | None" = None, name: str = "Triangle"):
        """
        cumulative: DataFrame, index = accident period labels (e.g. 2019..2024),
                    columns = development period labels (e.g. 1..6),
                    values = cumulative paid/incurred losses. Future cells = NaN.
        premium: optional Series indexed by accident period, used for BF / ELR / Cape Cod.
        """
        cumulative = cumulative.sort_index()
        cumulative = cumulative.reindex(sorted(cumulative.columns), axis=1)
        self.cumulative = cumulative
        self.premium = premium
        self.name = name

    @property
    def n_periods(self) -> int:
        return len(self.cumulative.columns)

    def incremental(self) -> pd.DataFrame:
        inc = self.cumulative.copy()
        cols = list(self.cumulative.columns)
        for i in range(len(cols) - 1, 0, -1):
            inc[cols[i]] = self.cumulative[cols[i]] - self.cumulative[cols[i - 1]]
        return inc

    def latest_diagonal(self) -> pd.Series:
        """Latest known cumulative value for each accident period."""
        out = {}
        for idx, row in self.cumulative.iterrows():
            known = row.dropna()
            if len(known) == 0:
                continue
            out[idx] = known.iloc[-1]
        return pd.Series(out)

    def latest_dev_period(self) -> pd.Series:
        """Development period label of the latest known diagonal cell, per accident period."""
        out = {}
        for idx, row in self.cumulative.iterrows():
            known = row.dropna()
            if len(known) == 0:
                continue
            out[idx] = known.index[-1]
        return pd.Series(out)

    def age_to_age_factors(self) -> pd.Series:
        """Volume-weighted age-to-age (link) factors, one per development transition."""
        cols = list(self.cumulative.columns)
        factors = {}
        for i in range(len(cols) - 1):
            c_from, c_to = cols[i], cols[i + 1]
            pair = self.cumulative[[c_from, c_to]].dropna()
            if len(pair) == 0 or pair[c_from].sum() == 0:
                factors[f"{c_from}-{c_to}"] = np.nan
                continue
            factors[f"{c_from}-{c_to}"] = pair[c_to].sum() / pair[c_from].sum()
        return pd.Series(factors)
