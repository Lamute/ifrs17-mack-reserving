"""
Demo of the new AI-assisted capabilities: smart data ingestion (messy dates,
Excel serials), data quality checks, methodology-document interpretation,
reinsurance gross/ceded/net, and the IFRS 17 LIC build-up.

Run with: python -m actuarial_ai.demo2   (from the folder containing actuarial_ai/)
"""
from __future__ import annotations

import io

import pandas as pd

from actuarial_ai.ingest.smart_loader import smart_read, parse_dates_robust
from actuarial_ai.ingest.data_quality import check_dataframe, check_triangle, explain_issues
from actuarial_ai.methodology.interpreter import extract_methodology_config, apply_methodology
from actuarial_ai.methods.reinsurance import run_gross_ceded_net
from actuarial_ai.methods.chain_ladder import mack_chain_ladder
from actuarial_ai.methods.ifrs17 import lic_buildup, lic_rollforward
from actuarial_ai.triangle import Triangle
from actuarial_ai.sample_data import sample_triangle_df, sample_premium


def demo_smart_ingest():
    print("\n################ 1. SMART DATA INGESTION (messy dates) ################")
    messy_csv = io.StringIO(
        "policy_no,loss_date,claim_amount,lob\n"
        "P001,15.01.2024,1250.50,Motor\n"
        "P002,16.01.2024,980,Motor\n"
        "P003,45301,2200,Property\n"      # Excel serial number typed as a plain number
        "P004,17.01.2024,not available,Motor\n"  # bad amount value
        "P005,18.01.2024,3100,Property\n"
    )
    result = smart_read(messy_csv, filename="messy_claims.csv")
    print("Inferred roles:")
    for col, (role, conf, reason) in result.roles.items():
        print(f"  {col:12s} -> {role:10s} (confidence {conf:.2f}) {reason}")
    print("\nParsed data:")
    print(result.data)
    print("\nLow-confidence columns needing user confirmation:", result.low_confidence_columns)

    print("\nDate parse method check on a pure dot-separated column:")
    s = pd.Series(["01.02.2023", "15.06.2023", "31.12.2023"])
    parsed, method = parse_dates_robust(s)
    print(parsed.tolist(), "method:", method)

    return result


def demo_data_quality(ingest_result):
    print("\n################ 2. DATA QUALITY CHECKS ################")
    issues = check_dataframe(ingest_result.data, ingest_result.roles)
    for i in issues:
        print(f"  [{i['severity']}] {i['column']}: {i['message']}")
    print("\nAI/templated summary:")
    print(explain_issues(issues))

    print("\n--- Triangle-level checks on the sample triangle, with an injected error ---")
    df = sample_triangle_df().copy()
    df.loc[2022, 3] = df.loc[2022, 2] * 0.5  # inject a decreasing-cumulative error
    triangle = Triangle(df, premium=sample_premium())
    t_issues = check_triangle(triangle)
    for i in t_issues:
        print(f"  [{i['severity']}] {i['column']}: {i['message']}")


def demo_methodology():
    print("\n################ 3. METHODOLOGY DOCUMENT INTERPRETATION ################")
    doc_text = (
        "Reserving Methodology - Sample Client\n\n"
        "Motor (attritional): use the Mack chain ladder on paid claims.\n"
        "Property: use Bornhuetter-Ferguson with an expected loss ratio of 70%.\n"
        "Risk adjustment: percentile approach at the 75th percentile confidence level for all lines.\n"
        "Discount rate: a risk-free yield curve plus an illiquidity premium of 50bps.\n"
    )
    try:
        config = extract_methodology_config(doc_text)
        print("Extracted config:")
        import json
        print(json.dumps(config, indent=2))

        triangle = Triangle(sample_triangle_df(), premium=sample_premium())
        results = apply_methodology(
            config,
            triangles_by_lob={"Motor": triangle, "Property": triangle},
            premiums_by_lob={"Motor": sample_premium(), "Property": sample_premium()},
        )
        for lob, (method, res) in results.items():
            print(f"\n{lob} -> method used: {method}")
            print(res)
    except RuntimeError as e:
        print(f"(Skipped live extraction: {e})")


def demo_reinsurance():
    print("\n################ 4. REINSURANCE: GROSS / CEDED / NET ################")
    gross_df = sample_triangle_df()
    ceded_df = gross_df * 0.3  # illustrative 30% quota share cession
    gross = Triangle(gross_df, premium=sample_premium())
    ceded = Triangle(ceded_df, premium=sample_premium() * 0.3)
    combined = run_gross_ceded_net(gross, ceded, method="mack_chain_ladder")
    print(combined.round(0))


def demo_ifrs17():
    print("\n################ 5. IFRS 17 LIC BUILD-UP ################")
    triangle = Triangle(sample_triangle_df(), premium=sample_premium())
    mack = mack_chain_ladder(triangle)["summary"]
    current = lic_buildup(mack, confidence_level=0.75)
    print(current.round(0))

    # simulate a "prior quarter" by shrinking the triangle by one diagonal
    prior_df = sample_triangle_df()
    prior_triangle = Triangle(prior_df, premium=sample_premium())
    prior_mack = mack_chain_ladder(prior_triangle)["summary"]
    prior_build = lic_buildup(prior_mack, confidence_level=0.75)

    rollforward = lic_rollforward(current, prior_build)
    print("\nLIC roll-forward vs prior period:")
    print(rollforward.round(0))


if __name__ == "__main__":
    ingest_result = demo_smart_ingest()
    demo_data_quality(ingest_result)
    demo_methodology()
    demo_reinsurance()
    demo_ifrs17()
