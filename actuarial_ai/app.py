"""
Actuarial AI Reserving Workbench
=================================
Streamlit app combining classical reserving methods (Basic Chain Ladder,
Mack Chain Ladder, Bornhuetter-Ferguson, Cape Cod) with an AI layer:
- ML challenger model and anomaly detection (Classic reserving mode)
- Smart data ingestion, data quality checks, methodology-document
  interpretation, reinsurance gross/ceded/net, and IFRS 17 LIC build-up
  (AI-assisted workflow mode)

Run with: streamlit run app.py
"""
import io
import os

import pandas as pd
import streamlit as st

from actuarial_ai.triangle import Triangle
from actuarial_ai.methods.chain_ladder import chain_ladder_summary, mack_chain_ladder
from actuarial_ai.methods.bornhuetter_ferguson import bornhuetter_ferguson, cape_cod
from actuarial_ai.methods.reinsurance import run_gross_ceded_net
from actuarial_ai.methods.ifrs17 import lic_buildup
from actuarial_ai.ml.anomaly import flag_development_anomalies
from actuarial_ai.ml.challenger import challenger_ultimate
from actuarial_ai.ai.narrative import generate_commentary
from actuarial_ai.excel_export import export_to_excel
from actuarial_ai.sample_data import sample_triangle_df, sample_premium
from actuarial_ai.ingest.smart_loader import smart_read, ROLES
from actuarial_ai.ingest.data_quality import check_dataframe, check_triangle, explain_issues
from actuarial_ai.methodology.interpreter import load_methodology_config, apply_methodology

st.set_page_config(page_title="Actuarial AI Reserving Workbench", layout="wide")
st.title("Actuarial AI Reserving Workbench")

mode = st.sidebar.radio("Workbench mode", ["Classic reserving", "AI-assisted workflow"])
st.sidebar.caption(
    "Set ANTHROPIC_API_KEY as an environment variable to enable live AI narrative, "
    "column-role confirmation, and methodology interpretation. Without it, everything "
    "that has a safe offline fallback still runs (templated commentary, heuristic column "
    "roles); methodology-document interpretation has no offline fallback and needs the key."
)

# ----------------------------------------------------------------------------------
# CLASSIC RESERVING MODE (chain ladder family + ML challenger + anomalies)
# ----------------------------------------------------------------------------------
if mode == "Classic reserving":
    st.caption(
        "Classical reserving methods, an ML challenger model, anomaly detection, "
        "and AI-drafted review commentary, in one workflow."
    )

    with st.sidebar:
        st.header("Data")
        use_sample = st.checkbox("Use sample triangle", value=True)
        uploaded = None
        if not use_sample:
            uploaded = st.file_uploader(
                "Upload cumulative triangle CSV (accident period as the first column, dev periods as columns)"
            )
        materiality = st.slider("Materiality threshold for AI commentary", 0.01, 0.50, 0.10, 0.01)

    if use_sample or uploaded is None:
        cum_df = sample_triangle_df()
        premium = sample_premium()
    else:
        cum_df = pd.read_csv(uploaded, index_col=0)
        cum_df.columns = [int(c) for c in cum_df.columns]
        premium = None

    triangle = Triangle(cum_df, premium=premium)

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        ["Triangle", "Classical methods", "ML challenger", "Anomalies", "AI commentary & export"]
    )

    with tab1:
        st.subheader("Cumulative loss triangle")
        st.dataframe(triangle.cumulative.style.format("{:,.0f}", na_rep=""))
        st.subheader("Volume-weighted age-to-age factors")
        st.dataframe(triangle.age_to_age_factors().to_frame("factor").style.format("{:.4f}"))

    with tab2:
        st.subheader("Basic Chain Ladder (BCL)")
        bcl = chain_ladder_summary(triangle)
        st.dataframe(bcl.style.format("{:,.0f}"))

        st.subheader("Mack Chain Ladder (point estimate + standard error)")
        mack = mack_chain_ladder(triangle)
        st.dataframe(
            mack["summary"].style.format(
                {"latest": "{:,.0f}", "ultimate": "{:,.0f}", "reserve": "{:,.0f}", "reserve_se": "{:,.0f}", "cv": "{:.1%}"}
            )
        )
        col1, col2 = st.columns(2)
        col1.metric("Total reserve", f"{mack['total_reserve']:,.0f}")
        col2.metric("Total reserve standard error", f"{mack['total_reserve_se']:,.0f}")

        bf, cc = None, None
        if premium is not None:
            st.subheader("Bornhuetter-Ferguson (illustrative 65% expected loss ratio)")
            bf = bornhuetter_ferguson(triangle, premium * 0.65)
            st.dataframe(bf.style.format("{:,.2f}"))

            st.subheader("Cape Cod")
            cc = cape_cod(triangle, premium)
            st.dataframe(cc.style.format("{:,.4f}"))

    with tab3:
        st.subheader("ML challenger ultimate (gradient boosting)")
        ml_result = challenger_ultimate(triangle)
        comparison = pd.DataFrame({"ultimate_classical": bcl["ultimate"]})
        if not ml_result.empty:
            comparison = comparison.join(ml_result)
            comparison["pct_diff"] = (comparison["ultimate_ml"] - comparison["ultimate_classical"]) / comparison["ultimate_classical"]
            st.dataframe(
                comparison.style.format({"ultimate_classical": "{:,.0f}", "ultimate_ml": "{:,.0f}", "pct_diff": "{:.1%}"})
            )
            st.bar_chart(comparison[["ultimate_classical", "ultimate_ml"]])
        else:
            st.info("Not enough observed triangle cells for a meaningful ML challenger fit on this dataset.")

    with tab4:
        st.subheader("Development pattern anomaly flags")
        anomalies = flag_development_anomalies(triangle)
        st.dataframe(anomalies.style.format({"ratio": "{:.4f}", "anomaly_score": "{:.3f}"}))

    with tab5:
        st.subheader("AI-drafted reserve review commentary")
        if not ml_result.empty:
            commentary = generate_commentary(comparison, materiality=materiality)
        else:
            commentary = "ML challenger unavailable for this dataset; commentary skipped."
        st.text(commentary)

        st.subheader("Export audit pack")
        if st.button("Build Excel export"):
            buf = io.BytesIO()
            sheets = {
                "Triangle": triangle.cumulative,
                "BCL Summary": bcl,
                "Mack Summary": mack["summary"],
                "BF": bf if bf is not None else pd.DataFrame(),
                "Cape Cod": cc if cc is not None else pd.DataFrame(),
                "ML Challenger": comparison if not ml_result.empty else pd.DataFrame(),
                "Anomalies": anomalies,
                "AI Commentary": commentary,
            }
            export_to_excel(buf, sheets)
            st.download_button(
                "Download Excel pack", data=buf.getvalue(), file_name="reserving_pack.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )

# ----------------------------------------------------------------------------------
# AI-ASSISTED WORKFLOW MODE (smart ingest, data quality, methodology, reinsurance, IFRS17)
# ----------------------------------------------------------------------------------
else:
    tabA, tabB, tabC, tabD, tabE = st.tabs(
        ["Smart Upload", "Data Quality", "Methodology", "Reinsurance", "IFRS 17 Build-up"]
    )

    with tabA:
        st.subheader("Upload any claims/premium extract")
        st.caption(
            "Handles dot-separated dates (15.01.2024), Excel serial numbers typed as plain "
            "numbers, mixed date formats, and unlabeled columns. The AI confirms or corrects "
            "a heuristic guess for each column's role; you can override any of them below."
        )
        up = st.file_uploader("CSV or Excel file", type=["csv", "xlsx", "xls"], key="smart_upload")
        if up is not None:
            result = smart_read(up, filename=up.name)
            st.write("Column roles (AI/heuristic guess, override if needed):")
            corrected = {}
            for col in result.data.columns:
                role, conf, reason = result.roles.get(col, ("unknown", 0.0, ""))
                idx = ROLES.index(role) if role in ROLES else ROLES.index("unknown")
                flag = " 🟡 low confidence -- please check" if conf < 0.65 else ""
                chosen = st.selectbox(f"`{col}`  (guess: {role}, confidence {conf:.0%}){flag}", ROLES, index=idx, key=f"role_{col}")
                corrected[col] = chosen
            st.dataframe(result.data)
            st.session_state["ingest_data"] = result.data
            st.session_state["ingest_roles"] = {c: (r, 1.0, "user-confirmed") for c, r in corrected.items()}
            st.success("Data loaded. Go to the Data Quality tab to check it before reserving.")
        else:
            st.info("Upload a file to see AI-assisted column detection in action.")

    with tabB:
        st.subheader("Automated data quality checks")
        if "ingest_data" in st.session_state:
            issues = check_dataframe(st.session_state["ingest_data"], st.session_state["ingest_roles"])
            if issues:
                st.dataframe(pd.DataFrame(issues))
            else:
                st.success("No issues detected by the automated checks.")
            st.subheader("AI review note")
            st.text(explain_issues(issues))
        else:
            st.info("Upload data in the Smart Upload tab first.")

    with tabC:
        st.subheader("Methodology-document interpretation")
        st.caption(
            "Upload a reserving methodology write-up (txt, docx, or pdf) describing which "
            "method, expected loss ratio, and risk adjustment approach applies per line of "
            "business. The AI extracts a structured, reviewable config; it never runs "
            "unreviewed -- check the extracted config below before using it."
        )
        if not os.environ.get("ANTHROPIC_API_KEY"):
            st.warning(
                "ANTHROPIC_API_KEY is not set. This feature has no offline fallback (reading "
                "free-text methodology reliably needs an LLM), so it will not run until a key is configured."
            )
        method_file = st.file_uploader("Methodology document", type=["txt", "docx", "pdf"], key="methodology_upload")
        if method_file is not None and st.button("Interpret methodology"):
            try:
                config = load_methodology_config(method_file, method_file.name)
                st.session_state["methodology_config"] = config
                st.json(config)
            except RuntimeError as e:
                st.error(str(e))
            except Exception as e:
                st.error(f"Could not parse this document: {e}")

        if "methodology_config" in st.session_state:
            st.subheader("Apply to the sample triangle (per line of business)")
            if st.button("Run reserving per the extracted methodology"):
                triangle = Triangle(sample_triangle_df(), premium=sample_premium())
                lobs = [lob["name"] for lob in st.session_state["methodology_config"].get("lines_of_business", [])]
                triangles_by_lob = {name: triangle for name in lobs}
                premiums_by_lob = {name: sample_premium() for name in lobs}
                results = apply_methodology(st.session_state["methodology_config"], triangles_by_lob, premiums_by_lob)
                for lob_name, (method_used, res) in results.items():
                    st.write(f"**{lob_name}** -- method used: `{method_used}`")
                    if isinstance(res, dict):
                        st.error(res.get("error", "Unknown error"))
                    else:
                        st.dataframe(res.style.format("{:,.2f}"))

    with tabD:
        st.subheader("Insurance / reinsurance: gross, ceded, net")
        st.caption("Illustrative quota-share split on the sample triangle; swap in your own gross/ceded CSVs the same way as the Classic mode.")
        ceded_pct = st.slider("Illustrative quota-share cession %", 0, 100, 30) / 100
        gross = Triangle(sample_triangle_df(), premium=sample_premium())
        ceded = Triangle(sample_triangle_df() * ceded_pct, premium=sample_premium() * ceded_pct)
        method_choice = st.selectbox("Method", ["mack_chain_ladder", "chain_ladder"], key="reins_method")
        combined = run_gross_ceded_net(gross, ceded, method=method_choice)
        st.dataframe(combined.style.format("{:,.0f}"))

    with tabE:
        st.subheader("IFRS 17 Liability for Incurred Claims (LIC) build-up")
        st.caption(
            "Covers the claims-liability side: central estimate (from Mack chain ladder) plus "
            "a risk adjustment at your chosen confidence level. Full Liability for Remaining "
            "Coverage (LRC) and CSM roll-forward need contract-boundary and discount-curve data "
            "specific to each client and are not generalized here -- see the README for the plan."
        )
        conf_level = st.slider("Risk adjustment confidence level", 0.50, 0.99, 0.75, 0.01)
        triangle = Triangle(sample_triangle_df(), premium=sample_premium())
        mack_summary = mack_chain_ladder(triangle)["summary"]
        buildup = lic_buildup(mack_summary, confidence_level=conf_level)
        st.dataframe(
            buildup.style.format(
                {"latest": "{:,.0f}", "ultimate": "{:,.0f}", "reserve": "{:,.0f}", "reserve_se": "{:,.0f}",
                 "risk_adjustment": "{:,.0f}", "risk_adjustment_confidence_level": "{:.0%}", "lic_total": "{:,.0f}"}
            )
        )
        st.metric("Total LIC (central estimate + risk adjustment)", f"{buildup['lic_total'].sum():,.0f}")
