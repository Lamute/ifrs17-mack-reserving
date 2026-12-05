"""
Chain Ladder reserving methods: classical volume-weighted chain ladder (BCL)
and Mack's (1993) distribution-free stochastic chain ladder.

Reference: Mack, T. (1993). "Distribution-free calculation of the standard
error of chain ladder reserve estimates." ASTIN Bulletin, 23(2), 213-225.

NOTE: this is a working implementation for a prototype reserving workbench.
Validate the standard-error output against a known benchmark (e.g. a
published Mack example, or the Taylor-Ashe triangle) before relying on it
for any production, audit, or regulatory purpose.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..triangle import Triangle


def _age_to_age_factors(cum: pd.DataFrame) -> list:
    cols = list(cum.columns)
    factors = []
    for i in range(len(cols) - 1):
        c_from, c_to = cols[i], cols[i + 1]
        pair = cum[[c_from, c_to]].dropna()
        denom = pair[c_from].sum()
        factors.append(pair[c_to].sum() / denom if denom else np.nan)
    return factors


def project_ultimate(triangle: Triangle) -> pd.DataFrame:
    """Projects the triangle to ultimate using volume-weighted chain ladder factors."""
    cum = triangle.cumulative.copy()
    cols = list(cum.columns)
    factors = _age_to_age_factors(cum)

    completed = cum.copy()
    for i in range(len(cols) - 1):
        c_from, c_to = cols[i], cols[i + 1]
        f = factors[i]
        missing_mask = completed[c_to].isna() & completed[c_from].notna()
        completed.loc[missing_mask, c_to] = completed.loc[missing_mask, c_from] * f
    return completed


def chain_ladder_summary(triangle: Triangle) -> pd.DataFrame:
    """Basic (volume-weighted) chain ladder point estimates: latest, ultimate, reserve."""
    completed = project_ultimate(triangle)
    ultimate = completed[completed.columns[-1]]
    latest = triangle.latest_diagonal()
    reserve = ultimate - latest
    return pd.DataFrame({"latest": latest, "ultimate": ultimate, "reserve": reserve})


def mack_chain_ladder(triangle: Triangle) -> dict:
    """
    Mack's distribution-free chain ladder: same point estimates as the
    classical chain ladder, plus standard errors of the reserve by
    accident period and in total.

    Returns a dict with keys: 'summary' (DataFrame), 'factors', 'sigma2',
    'total_reserve', 'total_reserve_se'.
    """
    cum = triangle.cumulative.copy()
    cols = list(cum.columns)
    n = len(cols)

    factors = _age_to_age_factors(cum)

    # sigma_k^2: weighted residual variance for each development transition
    sigma2 = []
    for i in range(n - 1):
        c_from, c_to = cols[i], cols[i + 1]
        pair = cum[[c_from, c_to]].dropna()
        m = len(pair)
        if m <= 1 or np.isnan(factors[i]):
            sigma2.append(np.nan)
            continue
        f = factors[i]
        resid = pair[c_from] * (pair[c_to] / pair[c_from] - f) ** 2
        sigma2.append(resid.sum() / (m - 1))

    # Mack's recommended extrapolation where sigma_k^2 can't be estimated directly
    for i in range(len(sigma2) - 1, -1, -1):
        if np.isnan(sigma2[i]):
            if i >= 2 and sigma2[i - 1] and sigma2[i - 2]:
                sigma2[i] = min(sigma2[i - 1], sigma2[i - 2], sigma2[i - 1] ** 2 / sigma2[i - 2])
            elif i >= 1:
                sigma2[i] = sigma2[i - 1]
            else:
                sigma2[i] = 0.0

    completed = project_ultimate(triangle)
    ultimate = completed[cols[-1]]
    latest = triangle.latest_diagonal()
    latest_dev = triangle.latest_dev_period()
    reserve = ultimate - latest

    mse = {}
    for idx in cum.index:
        if idx not in latest_dev:
            continue
        k_last = cols.index(latest_dev[idx])
        if k_last == n - 1:
            mse[idx] = 0.0
            continue
        total = 0.0
        running = latest[idx]
        for k in range(k_last, n - 1):
            f_k, s2_k = factors[k], sigma2[k]
            sum_c = cum[cols[k]].dropna().sum()
            if sum_c > 0 and f_k:
                total += (s2_k / f_k**2) * (1.0 / running + 1.0 / sum_c)
            running = running * f_k if f_k else running
        mse[idx] = (ultimate[idx] ** 2) * total

    se = pd.Series({k: np.sqrt(max(v, 0.0)) for k, v in mse.items()})

    summary = pd.DataFrame({"latest": latest, "ultimate": ultimate, "reserve": reserve, "reserve_se": se})
    summary["cv"] = summary["reserve_se"] / summary["reserve"].replace(0, np.nan)

    # Total reserve variance = sum of per-year variances + cross-accident-year
    # covariance terms (Mack 1993, simplified implementation).
    idxs = [i for i in cum.index if i in latest_dev]
    cross = 0.0
    for a in range(len(idxs)):
        for b in range(a + 1, len(idxs)):
            i_, j_ = idxs[a], idxs[b]
            k_common = max(cols.index(latest_dev[i_]), cols.index(latest_dev[j_]))
            if k_common >= n - 1:
                continue
            term = 0.0
            for k in range(k_common, n - 1):
                f_k, s2_k = factors[k], sigma2[k]
                sum_c = cum[cols[k]].dropna().sum()
                if sum_c > 0 and f_k:
                    term += (2 * s2_k) / (f_k**2 * sum_c)
            cross += ultimate[i_] * ultimate[j_] * term

    total_var = (summary["reserve_se"] ** 2).sum() + cross
    total_se = np.sqrt(max(total_var, 0.0))

    return {
        "summary": summary,
        "factors": factors,
        "sigma2": sigma2,
        "total_reserve": summary["reserve"].sum(),
        "total_reserve_se": total_se,
    }
