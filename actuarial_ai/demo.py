"""
Quick end-to-end demo (no Streamlit needed): runs every method on the sample
triangle and prints a summary of each. Use this to sanity-check the install
before launching the full app.

Run with: python -m actuarial_ai.demo   (from the project's parent directory)
"""
from __future__ import annotations

import pandas as pd

from actuarial_ai.triangle import Triangle
from actuarial_ai.methods.chain_ladder import chain_ladder_summary, mack_chain_ladder
from actuarial_ai.methods.bornhuetter_ferguson import bornhuetter_ferguson, cape_cod
from actuarial_ai.ml.anomaly import flag_development_anomalies
from actuarial_ai.ml.challenger import challenger_ultimate
from actuarial_ai.ai.narrative import generate_commentary
from actuarial_ai.sample_data import sample_triangle_df, sample_premium


def main():
    premium = sample_premium()
    triangle = Triangle(sample_triangle_df(), premium=premium)

    print("=== Age-to-age factors ===")
    print(triangle.age_to_age_factors())

    bcl = chain_ladder_summary(triangle)
    print("\n=== Basic Chain Ladder ===")
    print(bcl.round(0))

    mack = mack_chain_ladder(triangle)
    print("\n=== Mack Chain Ladder ===")
    print(mack["summary"].round(0))
    print(f"Total reserve: {mack['total_reserve']:,.0f}  SE: {mack['total_reserve_se']:,.0f}")

    expected_ultimate = premium * 0.65
    bf = bornhuetter_ferguson(triangle, expected_ultimate)
    print("\n=== Bornhuetter-Ferguson ===")
    print(bf.round(2))

    cc = cape_cod(triangle, premium)
    print("\n=== Cape Cod ===")
    print(cc.round(4))

    ml = challenger_ultimate(triangle)
    print("\n=== ML challenger ultimate ===")
    print(ml.round(0))

    comparison = pd.DataFrame({"ultimate_classical": bcl["ultimate"]}).join(ml)
    comparison["pct_diff"] = (comparison["ultimate_ml"] - comparison["ultimate_classical"]) / comparison["ultimate_classical"]
    print("\n=== Classical vs ML challenger ===")
    print(comparison.round(3))

    anomalies = flag_development_anomalies(triangle)
    print("\n=== Anomaly flags (top 5) ===")
    print(anomalies.head(5).round(4))

    print("\n=== AI commentary ===")
    print(generate_commentary(comparison))


if __name__ == "__main__":
    main()
