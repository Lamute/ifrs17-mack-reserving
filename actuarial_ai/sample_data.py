"""Illustrative sample loss triangle and premium, for demo purposes only (not real client data)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def sample_triangle_df() -> pd.DataFrame:
    np.random.seed(7)
    accident_years = list(range(2019, 2025))
    dev_periods = list(range(1, 7))
    base_ultimate = {2019: 1_000_000, 2020: 1_080_000, 2021: 1_150_000, 2022: 1_300_000, 2023: 1_420_000, 2024: 1_500_000}
    dev_pattern = [0.35, 0.60, 0.78, 0.89, 0.96, 1.00]

    data = {}
    for ay in accident_years:
        row = []
        periods_elapsed = (max(accident_years) - ay) + 1
        for d_i in range(len(dev_periods)):
            if d_i < periods_elapsed:
                noise = np.random.normal(1.0, 0.02)
                row.append(round(base_ultimate[ay] * dev_pattern[d_i] * noise, 0))
            else:
                row.append(np.nan)
        data[ay] = row
    df = pd.DataFrame(data, index=dev_periods).T
    df.columns = dev_periods
    return df


def sample_premium() -> pd.Series:
    return pd.Series(
        {2019: 1_600_000, 2020: 1_700_000, 2021: 1_800_000, 2022: 2_000_000, 2023: 2_150_000, 2024: 2_300_000}
    )
