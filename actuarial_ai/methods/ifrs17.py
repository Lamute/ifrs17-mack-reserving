"""
IFRS 17 Liability for Incurred Claims (LIC) build-up: risk adjustment and a
central-estimate-plus-RA roll-forward.

SCOPE AND HONESTY NOTE: this module covers the LIC side (claims liability),
which follows directly from the reserving engine already in this project.
It deliberately does NOT attempt a full Liability for Remaining Coverage
(LRC) or Contractual Service Margin (CSM) roll-forward -- those need
contract-boundary, coverage-unit, and discount-curve data that is specific
to each client's contracts and cannot be generalized safely here. Treat
this as the claims-liability building block of a full IFRS 17 build-up,
not the whole standard.
"""
from __future__ import annotations

import pandas as pd

try:
    from scipy.stats import norm

    def _z_for_percentile(p: float) -> float:
        return float(norm.ppf(p))
except Exception:  # scipy not available: Acklam-style rational approximation of the inverse normal CDF
    def _z_for_percentile(p: float) -> float:
        # Beasley-Springer-Moro approximation, adequate for 0.5 < p < 0.999
        a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
             1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
        b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
             6.680131188771972e+01, -1.328068155288572e+01]
        c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
             -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
        d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00]
        p_low, p_high = 0.02425, 1 - 0.02425
        if p < p_low:
            q = (-2 * __import__("math").log(p)) ** 0.5
            return (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
        if p <= p_high:
            q = p - 0.5
            r = q * q
            return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q / (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1)
        q = (-2 * __import__("math").log(1 - p)) ** 0.5
        return -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)


def risk_adjustment_percentile(reserve_se: pd.Series, confidence_level: float = 0.75) -> pd.Series:
    """
    Risk adjustment as a percentile (confidence-level) loading on the Mack
    standard error, i.e. RA = z(confidence_level) * reserve_se, treating the
    reserve distribution as approximately normal around the central estimate.
    This is one recognized, simple approach among several (others include
    cost-of-capital); it reuses the same SE already produced by the Mack
    chain ladder rather than introducing a separate stochastic model.
    """
    z = _z_for_percentile(confidence_level)
    return (reserve_se * z).clip(lower=0)


def lic_central_estimate(mack_summary: pd.DataFrame) -> pd.DataFrame:
    """Central estimate of the Liability for Incurred Claims = the undiscounted reserve
    (ultimate - paid/reported to date) from the Mack chain ladder summary."""
    return mack_summary[["latest", "ultimate", "reserve", "reserve_se"]].copy()


def lic_buildup(mack_summary: pd.DataFrame, confidence_level: float = 0.75) -> pd.DataFrame:
    """
    Produces a per-accident-period LIC build-up: central estimate, risk
    adjustment (at the given confidence level), and total LIC = central
    estimate + risk adjustment.
    """
    out = lic_central_estimate(mack_summary)
    out["risk_adjustment"] = risk_adjustment_percentile(out["reserve_se"], confidence_level)
    out["risk_adjustment_confidence_level"] = confidence_level
    out["lic_total"] = out["reserve"] + out["risk_adjustment"]
    return out


def lic_rollforward(current: pd.DataFrame, prior: "pd.DataFrame | None" = None) -> pd.DataFrame:
    """
    Simplified LIC movement between two periods' build-ups (e.g. this
    quarter vs last quarter), decomposed into:
      - opening LIC (prior period's closing LIC, where available)
      - net movement (current - opening), labeled as a combination of new
        claims incurred, claims paid, and changes in estimate/risk
        adjustment -- a full decomposition into each of those separately
        needs period cash-flow data this module does not assume is available.
      - closing LIC (current period's LIC)
    """
    current = current.copy()
    if prior is None:
        current["opening_lic"] = 0.0
        current["net_movement"] = current["lic_total"]
        current["closing_lic"] = current["lic_total"]
        return current[["opening_lic", "net_movement", "closing_lic"]]

    merged = current[["lic_total"]].join(prior[["lic_total"]], lsuffix="_current", rsuffix="_prior", how="outer")
    merged["opening_lic"] = merged["lic_total_prior"].fillna(0.0)
    merged["closing_lic"] = merged["lic_total_current"].fillna(0.0)
    merged["net_movement"] = merged["closing_lic"] - merged["opening_lic"]
    return merged[["opening_lic", "net_movement", "closing_lic"]]
