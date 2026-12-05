"""Anomaly detection on triangle development patterns using Isolation Forest."""
from __future__ import annotations

import pandas as pd
from sklearn.ensemble import IsolationForest

from ..triangle import Triangle


def flag_development_anomalies(triangle: Triangle, contamination: float = 0.1) -> pd.DataFrame:
    """
    Flags accident-period development-period age-to-age ratios that look
    anomalous relative to the rest of the triangle (e.g. a one-off large
    claim, a data entry error, or a genuine shift in claims experience).

    Returns a long DataFrame: accident_period, dev_transition, ratio,
    anomaly_score (higher = more anomalous), is_anomaly.
    """
    cum = triangle.cumulative
    cols = list(cum.columns)
    records = []
    for i in range(len(cols) - 1):
        c_from, c_to = cols[i], cols[i + 1]
        pair = cum[[c_from, c_to]].dropna()
        for idx, row in pair.iterrows():
            if row[c_from] == 0:
                continue
            records.append(
                {"accident_period": idx, "dev_transition": f"{c_from}-{c_to}", "ratio": row[c_to] / row[c_from]}
            )

    df = pd.DataFrame(records)
    if len(df) < 4:
        df["anomaly_score"] = 0.0
        df["is_anomaly"] = False
        return df

    X = df[["ratio"]].values
    n_est = min(200, max(10, len(df) * 5))
    clf = IsolationForest(contamination=contamination, random_state=42, n_estimators=n_est)
    clf.fit(X)
    df["anomaly_score"] = -clf.decision_function(X)
    df["is_anomaly"] = clf.predict(X) == -1
    return df.sort_values("anomaly_score", ascending=False).reset_index(drop=True)
