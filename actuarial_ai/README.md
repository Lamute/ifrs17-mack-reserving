# Actuarial AI Reserving Workbench

A system combining classical non-life reserving methods with an AI layer:
smart data ingestion, automated data quality checks, a machine-learning
challenger model, anomaly detection, methodology-document interpretation,
insurance/reinsurance (gross/ceded/net) support, an IFRS 17 LIC build-up,
and AI-drafted review commentary. Built as a single Python project so every
layer is visible and extensible, rather than a black box.

## Two modes in the app

- **Classic reserving**: upload a clean triangle (or use the sample data),
  get BCL/Mack/BF/Cape Cod, an ML challenger, anomaly flags, AI commentary,
  and an Excel export.
- **AI-assisted workflow**: upload a *messy, real-world* extract in any
  shape, let the AI infer and let you confirm column roles, run data
  quality checks, upload a methodology document to auto-configure the
  reserving method per line of business, compare gross/ceded/net, and
  produce an IFRS 17 LIC build-up.

## What's in here

| Layer | Module | What it does |
|---|---|---|
| Data | `triangle.py` | `Triangle` class: holds a cumulative loss triangle, computes age-to-age factors, latest diagonal |
| Classical actuarial | `methods/chain_ladder.py` | Basic (volume-weighted) Chain Ladder, and Mack's stochastic Chain Ladder with standard errors |
| Classical actuarial | `methods/bornhuetter_ferguson.py` | Bornhuetter-Ferguson, Expected Loss Ratio, Cape Cod |
| Classical actuarial | `methods/reinsurance.py` | Runs any method on gross, ceded, and the derived net triangle side by side |
| Classical actuarial | `methods/ifrs17.py` | Risk adjustment (percentile method) and IFRS 17 LIC central-estimate build-up and roll-forward |
| AI / ML | `ml/challenger.py` | Gradient-boosting challenger model: an independent ultimate-loss estimate to cross-check the classical methods |
| AI / ML | `ml/anomaly.py` | Isolation-forest anomaly detection on development-factor ratios, to flag suspect data or unusual claims |
| AI ingestion | `ingest/smart_loader.py` | Robust date parsing (dot-separated, Excel serials, mixed formats) and AI/heuristic column-role inference |
| AI ingestion | `ingest/data_quality.py` | Deterministic data-quality checks (text-as-date, non-numeric amounts, non-monotonic triangle, duplicates, outliers) plus an AI-written review note |
| AI configuration | `methodology/interpreter.py` | Reads an uploaded methodology document and extracts a structured, per-line-of-business method/ELR/risk-adjustment config, which the engine then applies automatically |
| Generative AI | `ai/narrative.py` | Drafts a plain-language reserve review commentary; uses the Anthropic API if configured, otherwise a rule-based template |
| Output | `excel_export.py` | Audit-pack style Excel export of every table and the commentary |
| App | `app.py` | Streamlit UI with both modes described above |
| Demos | `demo.py`, `demo2.py` | Command-line runs of the classic engine and the AI-assisted capabilities, no Streamlit needed |

## Design principle: AI as challenger and co-pilot, not replacement

The classical methods (chain ladder, Mack, BF, Cape Cod) are the methods an
auditor or regulator expects to see as the certified reserve estimate. The
ML challenger model and anomaly detector sit alongside them as an
independent check, flagging where they diverge for actuary review, rather
than silently replacing the actuarial estimate with a black box. This
mirrors where professional guidance (IFoA / FRC) has landed on AI in
actuarial models: governance, explainability, and human sign-off stay in
place even as AI augments the workflow. The methodology interpreter follows
the same rule: it always shows the extracted config for review before it
is applied to real numbers, and it flags (in `unmapped_text`) anything it
could not confidently map, rather than guessing silently.

## Being direct about what "reads any data, does any methodology" means here

- **Dates**: the smart loader explicitly handles dot-separated dates
  (`15.01.2024`), Excel serial numbers typed as plain numbers, and several
  other common formats, picking whichever parses the most values in a
  column. If a single column genuinely mixes formats (some rows dot-dates,
  some rows serial numbers), the parser picks the best overall strategy
  and flags whatever that strategy can't parse as a data-quality issue,
  rather than silently guessing row by row. That's a deliberate choice:
  a flagged value you check is safer than a silently misparsed one.
- **Column roles**: the AI confirms or corrects a heuristic guess using
  real sample values, but every column is shown to you with its confidence
  level so you can override it before anything is reserved on top of it.
- **"Any methodology"**: the methodology interpreter maps free text onto
  the classical methods already implemented here (chain ladder, Mack, BF,
  ELR, Cape Cod). If a document describes something else (e.g. an
  individual-claim or machine-learning method), it is flagged in
  `unmapped_text` for you to review and implement explicitly, rather than
  silently approximated. There is no version of this that safely runs
  with zero human review of the extracted config -- that is a feature,
  not a current limitation, given what IFRS 17 sign-off requires.

**This is a working prototype, not a validated production system.** Before
relying on this for any client deliverable, regulatory submission, or audit
sign-off:
- Validate the Mack standard-error output against a published benchmark
  (e.g. a textbook Mack example, or the Taylor-Ashe triangle).
- Review the ML challenger's assumptions (it is a simple gradient-boosting
  fit on accident/development index and prior cumulative; it has no
  knowledge of exposure, tail risk beyond the triangle's own development
  periods, or business context).
- Treat the AI commentary, the extracted methodology config, and the
  inferred column roles as drafts for actuary review, never as a final
  sign-off.

## Running it

```bash
pip install -r actuarial_ai/requirements.txt

# quick command-line checks (run from the folder that CONTAINS actuarial_ai/)
python -m actuarial_ai.demo    # classic engine
python -m actuarial_ai.demo2   # smart ingest, data quality, methodology, reinsurance, IFRS17

# full interactive app (both modes, via the sidebar)
streamlit run actuarial_ai/app.py
```

To enable live AI features (narrative commentary, column-role confirmation,
and methodology-document interpretation, which has no offline fallback),
set an API key before launching:

```bash
export ANTHROPIC_API_KEY=sk-ant-...
# optional: export ANTHROPIC_MODEL=claude-sonnet-5-5
streamlit run actuarial_ai/app.py
```

## Using your own data

**Classic reserving mode**: uncheck "Use sample triangle" and upload a CSV
where the first column is the accident period and the remaining columns
are development periods, with unobserved future cells left blank.

**AI-assisted workflow mode**: upload a raw claims/premium extract in
whatever shape your system produces it in (Smart Upload tab) -- the app
infers column roles for you to confirm, then flags data quality issues,
before any reserving is run.

## Extending further

Natural next phases, each as its own module following the same pattern:

- **Pricing**: a `methods/pricing.py` with GLM/GBM frequency-severity models
- **Full IFRS 17 roll-forward**: LRC and CSM on top of the LIC build-up
  already here, once contract-boundary, coverage-unit, and discount-curve
  data for a specific client is available (deliberately out of scope for
  a generalized tool -- see `methods/ifrs17.py`'s docstring)
- **Mortality / longevity**: a `methods/mortality.py` for life reserving
- **RAG over IFRS 17 standard text and your accounting policy manual**, to
  ground the AI commentary and disclosure drafting in the actual source
  documents (vector store + retrieval step ahead of `ai/narrative.py`)
- **Per-cell (not per-column) date parsing**, if real client data turns out
  to mix formats within a single column often enough to be worth the
  added complexity

Tell me which of these to build next and I'll add it in the same style.
