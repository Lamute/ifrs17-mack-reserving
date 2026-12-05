"""
Data quality checks: the deterministic checks an actuary would do manually
in Excel (is this column actually a date, are there text values in an
amount column, does the triangle develop sensibly), plus an AI layer that
turns the raw list of flags into a plain-language review note.

The checks themselves are NOT done by an LLM -- they are ordinary pandas
logic, because "is this value numeric" should never depend on a model's
mood. The AI layer only explains and prioritizes what was already found
deterministically.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd


def check_dataframe(df: pd.DataFrame, roles: dict) -> list:
    """General column-level checks. `roles` maps column -> (role, confidence, reason)
    as returned by ingest.smart_loader.smart_read."""
    issues = []
    for col in df.columns:
        role = roles.get(col, ("unknown", 0, ""))[0]
        s = df[col]
        n = len(s)
        if n == 0:
            continue

        missing = s.isna().sum()
        if missing > 0:
            issues.append(
                {"severity": "info" if missing / n < 0.05 else "warning", "column": col,
                 "message": f"{missing} of {n} values ({missing / n:.1%}) are missing."}
            )

        if role == "date":
            if s.notna().sum() / n < 0.95:
                issues.append(
                    {"severity": "warning", "column": col,
                     "message": "More than 5% of values could not be parsed as a date -- "
                                "check for mixed date formats or text entries (e.g. 'N/A', 'TBC')."}
                )
        elif role == "amount":
            if s.notna().sum() / n < 0.98:
                issues.append(
                    {"severity": "warning", "column": col,
                     "message": "This amount column has non-numeric values (e.g. stray text, "
                                "currency symbols, or blanks) that were coerced to missing."}
                )
            negative = (s < 0).sum() if s.notna().any() else 0
            if negative > 0:
                issues.append(
                    {"severity": "info", "column": col,
                     "message": f"{negative} negative values found -- confirm these are genuine "
                                "recoveries/reversals and not data entry errors."}
                )

    duplicate_keys = df.duplicated().sum()
    if duplicate_keys > 0:
        issues.append(
            {"severity": "warning", "column": "(all columns)",
             "message": f"{duplicate_keys} fully duplicate rows found -- check for double-counted records."}
        )

    return issues


def check_triangle(triangle) -> list:
    """Reserving-specific checks on a Triangle's cumulative data."""
    issues = []
    cum = triangle.cumulative
    cols = list(cum.columns)

    for idx, row in cum.iterrows():
        known = row.dropna()
        for i in range(1, len(known)):
            if known.iloc[i] < known.iloc[i - 1]:
                issues.append(
                    {"severity": "warning", "column": str(idx),
                     "message": f"Accident period {idx}: cumulative value decreases from development "
                                f"period {known.index[i-1]} to {known.index[i]} ({known.iloc[i-1]:,.0f} -> "
                                f"{known.iloc[i]:,.0f}). Cumulative losses should not decrease; check for "
                                "a large recovery/reversal or a data error."}
                )

    inc = triangle.incremental()
    for col in cols[1:]:
        vals = inc[col].dropna()
        if len(vals) < 3:
            continue
        mean, std = vals.mean(), vals.std()
        if std == 0 or np.isnan(std):
            continue
        z = (vals - mean) / std
        outliers = vals[z.abs() > 2.5]
        for idx, val in outliers.items():
            issues.append(
                {"severity": "info", "column": str(col),
                 "message": f"Accident period {idx}, development period {col}: incremental value "
                            f"{val:,.0f} is a statistical outlier versus the rest of this development "
                            "column -- worth a second look before relying on this cell."}
            )

    expected_shape = len(cum.index)
    if len(cols) < 2:
        issues.append({"severity": "warning", "column": "(triangle)", "message": "Fewer than 2 development periods; chain-ladder factors cannot be computed."})

    return issues


def _template_summary(issues: list) -> str:
    if not issues:
        return "No data quality issues detected."
    warnings = [i for i in issues if i["severity"] == "warning"]
    infos = [i for i in issues if i["severity"] == "info"]
    lines = [f"Data quality review: {len(warnings)} warning(s), {len(infos)} info flag(s)."]
    for i in warnings + infos:
        lines.append(f"- [{i['severity'].upper()}] {i['column']}: {i['message']}")
    return "\n".join(lines)


def explain_issues(issues: list) -> str:
    """Turns the deterministic issue list into a prioritized, plain-language note.
    Uses the Anthropic API if configured, otherwise a direct templated listing."""
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key or not issues:
        return _template_summary(issues)

    try:
        import anthropic
        import json as _json

        client = anthropic.Anthropic(api_key=api_key)
        model = os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-5-5")
        prompt = (
            "You are an actuarial data quality reviewer. Below is a JSON list of data issues "
            "detected automatically in a claims/premium dataset before reserving. Write a short, "
            "prioritized review note (most serious first) in plain language for the actuary who "
            "will run the reserving exercise, grouping related issues and recommending whether "
            "each needs to be fixed before running the models or can proceed with a caveat. "
            "Do not invent issues beyond what is listed.\n\n" + _json.dumps(issues, default=str)
        )
        resp = client.messages.create(model=model, max_tokens=700, messages=[{"role": "user", "content": prompt}])
        return resp.content[0].text
    except Exception as exc:
        return _template_summary(issues) + f"\n\n(Live AI summary unavailable: {exc})"
