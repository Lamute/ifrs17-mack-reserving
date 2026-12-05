"""
Bornhuetter-Ferguson, Expected Loss Ratio, and Cape Cod reserving methods.

These methods blend an a priori expected ultimate (from premium x expected
loss ratio) with the chain-ladder development pattern, and are the standard
complement to the chain ladder for immature accident periods.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..triangle import Triangle
from .chain_ladder import _age_to_age_factors


def _cdf_to_ultimate(factors: list) -> list:
    """Cumulative development factors to ultimate, one per development period (tail = 1.0)."""
    n = len(factors) + 1
    cdf = [1.0] * n
    running = 1.0
    for k in range(len(factors) - 1, -1, -1):
        running *= factors[k]
        cdf[k] = running
    return cdf


def bornhuetter_ferguson(triangle: Triangle, expected_ultimate: pd.Series) -> pd.DataFrame:
    cum = triangle.cumulative
    cols = list(cum.columns)
    factors = _age_to_age_factors(cum)
    cdf = _cdf_to_ultimate(factors)

    latest = triangle.latest_diagonal()
    latest_dev = triangle.latest_dev_period()

    rows = {}
    for idx in cum.index:
        if idx not in latest_dev:
            continue
        k = cols.index(latest_dev[idx])
        pct_reported = 1.0 / cdf[k] if cdf[k] else np.nan
        pct_unreported = 1.0 - pct_reported
        eu = expected_ultimate.get(idx, np.nan)
        reserve = eu * pct_unreported
        ultimate = latest[idx] + reserve
        rows[idx] = {
            "latest": latest[idx],
            "pct_reported": pct_reported,
            "expected_ultimate": eu,
            "reserve": reserve,
            "ultimate": ultimate,
        }
    return pd.DataFrame(rows).T


def expected_loss_ratio(triangle: Triangle, premium: pd.Series, elr) -> pd.DataFrame:
    """Pure a priori method: ultimate = premium x expected loss ratio (no triangle development used)."""
    latest = triangle.latest_diagonal()
    if isinstance(elr, (int, float)):
        elr = pd.Series(elr, index=premium.index)
    ultimate = premium * elr
    reserve = ultimate - latest
    return pd.DataFrame({"latest": latest, "premium": premium, "elr": elr, "ultimate": ultimate, "reserve": reserve})


def cape_cod(triangle: Triangle, premium: pd.Series) -> pd.DataFrame:
    """Cape Cod: like Bornhuetter-Ferguson, but the expected loss ratio is derived from the
    data itself using used-up (exposure-weighted) premium, rather than supplied externally."""
    cum = triangle.cumulative
    cols = list(cum.columns)
    factors = _age_to_age_factors(cum)
    cdf = _cdf_to_ultimate(factors)
    latest = triangle.latest_diagonal()
    latest_dev = triangle.latest_dev_period()

    used_up = {}
    for idx in cum.index:
        if idx not in latest_dev:
            continue
        k = cols.index(latest_dev[idx])
        pct_reported = 1.0 / cdf[k] if cdf[k] else np.nan
        used_up[idx] = premium[idx] * pct_reported
    used_up = pd.Series(used_up)

    elr = latest.sum() / used_up.sum()

    rows = {}
    for idx in cum.index:
        if idx not in latest_dev:
            continue
        k = cols.index(latest_dev[idx])
        pct_reported = 1.0 / cdf[k] if cdf[k] else np.nan
        pct_unreported = 1.0 - pct_reported
        expected_ultimate = premium[idx] * elr
        reserve = expected_ultimate * pct_unreported
        ultimate = latest[idx] + reserve
        rows[idx] = {
            "latest": latest[idx],
            "pct_reported": pct_reported,
            "cape_cod_elr": elr,
            "expected_ultimate": expected_ultimate,
            "reserve": reserve,
            "ultimate": ultimate,
        }
    return pd.DataFrame(rows).T
