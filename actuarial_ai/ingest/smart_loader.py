"""
Smart data ingestion: robust date parsing and AI-assisted column-role
inference, so the workbench can accept a CSV/Excel export in whatever
shape a client's system produces it in, rather than requiring one fixed
template.

What this realistically does:
- Tries several date-parsing strategies per column (ISO, dot-separated
  dd.mm.yyyy, slash-separated, Excel serial numbers, and plain pandas
  inference) and picks whichever parses the highest fraction of values.
- Scores every column against candidate actuarial roles (date, amount,
  accident period, development period, id, categorical) using cheap
  heuristics, then, if an LLM is configured, asks it to confirm or
  correct the heuristic guess using a small sample of real values.
- Always returns a confidence per column. Low-confidence columns are
  meant to be shown to the user to confirm or override (see app.py) --
  this module narrows the problem for a human, it does not remove the
  human from the loop.
"""
from __future__ import annotations

import json
import os
import re
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", message=".*Could not infer format.*")
warnings.filterwarnings("ignore", message=".*Parsing dates in.*when dayfirst.*")

ROLES = ["date", "amount", "accident_period", "development_period", "id", "lob", "categorical", "unknown"]

_DATE_PATTERNS = [
    ("%Y-%m-%d", r"^\d{4}-\d{2}-\d{2}$"),
    ("%d.%m.%Y", r"^\d{1,2}\.\d{1,2}\.\d{4}$"),
    ("%d.%m.%y", r"^\d{1,2}\.\d{1,2}\.\d{2}$"),
    ("%d/%m/%Y", r"^\d{1,2}/\d{1,2}/\d{4}$"),
    ("%m/%d/%Y", r"^\d{1,2}/\d{1,2}/\d{4}$"),
    ("%d-%m-%Y", r"^\d{1,2}-\d{1,2}-\d{4}$"),
]


def _safe_to_datetime(*args, **kwargs) -> pd.Series:
    """pd.to_datetime wrapper that never raises.

    Newer pandas versions can raise ValueError (e.g. from the internal
    mixed-input check in array_to_datetime) for genuinely messy/mixed-format
    columns even when errors="coerce" is passed -- "coerce" is meant to turn
    unparseable values into NaT, not to guarantee the call never raises. Since
    this whole module exists specifically to tolerate messy real-world data,
    any such failure is treated as "this parsing strategy doesn't apply here"
    rather than letting the app crash.
    """
    try:
        result = pd.to_datetime(*args, **kwargs)
        if not isinstance(result, pd.Series):
            result = pd.Series(result)
        return result
    except (ValueError, TypeError):
        # Build an all-NaT series matching the length/index of whichever
        # positional/keyword argument looks like the data being parsed.
        data = args[0] if args else kwargs.get("arg")
        if isinstance(data, pd.Series):
            return pd.Series(pd.NaT, index=data.index)
        try:
            n = len(data)
        except TypeError:
            n = 1
        return pd.Series([pd.NaT] * n)


def parse_dates_robust(series: pd.Series) -> tuple[pd.Series, str]:
    """
    Tries several date-parsing strategies and returns (parsed_series, method_used).
    Handles: ISO dates, dot-separated dd.mm.yyyy / dd.mm.yy, slash/dash
    separated dates, Excel serial date numbers, and a plain-number fallback
    (e.g. a date typed as 20240115 or an Excel serial like 45300), while
    tolerating columns that are genuinely not date-like or that mix several
    incompatible formats (such columns simply fail to beat any strategy's
    score and fall through with method "none").
    """
    raw = series.astype(str).str.strip()
    non_null = raw[raw.str.lower() != "nan"]
    if len(non_null) == 0:
        return _safe_to_datetime(series, errors="coerce"), "empty"

    best_result, best_method, best_score = _safe_to_datetime(series, errors="coerce"), "none", -1.0

    # 1) explicit format patterns (handles the "full stop" dd.mm.yyyy case explicitly)
    for fmt, pattern in _DATE_PATTERNS:
        matches = non_null.str.match(pattern)
        if matches.sum() == 0:
            continue
        parsed = _safe_to_datetime(raw, format=fmt, errors="coerce")
        score = parsed.notna().sum() / len(raw)
        if score > best_score:
            best_result, best_method, best_score = parsed, f"format:{fmt}", score

    # 2) Excel serial date numbers (e.g. 45300 for 2024-01-15), including when
    #    read as plain numbers because the source file had no date formatting
    numeric = pd.to_numeric(raw, errors="coerce")
    plausible_serial = numeric.between(20000, 60000)  # roughly 1954-2064
    if plausible_serial.sum() / max(len(raw), 1) > 0.5:
        parsed = _safe_to_datetime(numeric, unit="D", origin="1899-12-30", errors="coerce")
        score = parsed.notna().sum() / len(raw)
        if score > best_score:
            best_result, best_method, best_score = parsed, "excel_serial", score

    # 3) 8-digit numeric dates (YYYYMMDD) typed in as a plain number
    eight_digit = raw.str.match(r"^\d{8}$")
    if eight_digit.sum() / max(len(raw), 1) > 0.5:
        parsed = _safe_to_datetime(raw, format="%Y%m%d", errors="coerce")
        score = parsed.notna().sum() / len(raw)
        if score > best_score:
            best_result, best_method, best_score = parsed, "yyyymmdd_number", score

    # 4) fallback: let pandas infer, dayfirst True then False, keep the better one
    for dayfirst in (True, False):
        parsed = _safe_to_datetime(raw, errors="coerce", dayfirst=dayfirst)
        score = parsed.notna().sum() / len(raw)
        if score > best_score:
            best_result, best_method, best_score = parsed, f"pandas_inferred(dayfirst={dayfirst})", score

    return best_result, best_method


def _heuristic_role(col_name: str, s: pd.Series) -> tuple[str, float]:
    """Cheap, deterministic first guess at a column's role, with a confidence 0-1."""
    name = col_name.lower()
    non_null = s.dropna()
    if len(non_null) == 0:
        return "unknown", 0.0

    numeric = pd.to_numeric(non_null.astype(str).str.replace(",", "", regex=False), errors="coerce")
    pct_numeric = numeric.notna().sum() / len(non_null)

    _, date_method = parse_dates_robust(s)
    parsed_dates, _ = parse_dates_robust(s)
    pct_date = parsed_dates.notna().sum() / len(non_null)

    cardinality_ratio = non_null.nunique() / len(non_null)

    if re.search(r"(^|_)date(_|$)|_dt$|^dt_", name) and pct_date > 0.6:
        return "date", 0.9
    if pct_date > 0.85 and pct_numeric < 0.5:
        return "date", 0.75
    if re.search(r"accident|loss.?year|underwriting.?year|uw.?year|origin", name):
        return "accident_period", 0.85
    if re.search(r"dev(elopment)?.?(period|year|month|quarter)|lag", name):
        return "development_period", 0.85
    if re.search(r"amount|paid|incurred|claim.?cost|premium|reserve|loss", name) and pct_numeric > 0.5:
        return "amount", 0.8
    if re.search(r"^id$|_id$|policy.?no|claim.?no|reference", name):
        return "id", 0.8
    if re.search(r"lob|line.?of.?business|class|product|peril", name):
        return "lob", 0.7
    if pct_numeric > 0.85:
        return "amount", 0.55
    if cardinality_ratio < 0.2:
        return "categorical", 0.5
    return "unknown", 0.2


def _llm_confirm_roles(df: pd.DataFrame, heuristic: dict) -> dict:
    """If an LLM is configured, ask it to confirm/correct the heuristic column roles
    using real sample values. Falls back silently to the heuristic guesses on any
    error (missing key, network, bad response) so the pipeline never hard-fails."""
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        return heuristic

    try:
        import anthropic

        client = anthropic.Anthropic(api_key=api_key)
        model = os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-5-5")

        sample_desc = []
        for col in df.columns:
            sample_vals = df[col].dropna().astype(str).head(5).tolist()
            sample_desc.append(
                {"column": str(col), "heuristic_guess": heuristic[col][0], "sample_values": sample_vals}
            )

        prompt = (
            "You are helping classify spreadsheet columns from an insurance claims/premium "
            "extract for actuarial reserving. For each column, choose the single best role from "
            f"this fixed list: {ROLES}. A heuristic guess and five real sample values are given "
            "per column. Correct the guess if the sample values clearly indicate otherwise "
            "(e.g. a column named 'col_7' containing dates is role 'date', not 'unknown'). "
            "Respond with ONLY a JSON object mapping column name to {\"role\": ..., \"confidence\": 0-1, "
            "\"reason\": \"<one short phrase>\"}. No prose outside the JSON.\n\n"
            f"{json.dumps(sample_desc, default=str)}"
        )
        resp = client.messages.create(model=model, max_tokens=1200, messages=[{"role": "user", "content": prompt}])
        text = resp.content[0].text.strip()
        text = re.sub(r"^```json|```$", "", text.strip(), flags=re.MULTILINE).strip()
        llm_roles = json.loads(text)

        merged = dict(heuristic)
        for col, info in llm_roles.items():
            if col in merged and info.get("role") in ROLES:
                merged[col] = (info["role"], float(info.get("confidence", 0.6)), info.get("reason", ""))
        return merged
    except Exception:
        return heuristic


@dataclass
class IngestResult:
    data: pd.DataFrame
    roles: dict = field(default_factory=dict)       # column -> (role, confidence, reason)
    date_parse_methods: dict = field(default_factory=dict)  # column -> method string used
    low_confidence_columns: list = field(default_factory=list)


def smart_read(path_or_buffer, filename: str = "") -> IngestResult:
    """Reads a CSV or Excel file of unknown shape and infers column roles."""
    name = filename.lower()
    if name.endswith((".xlsx", ".xls")):
        df = pd.read_excel(path_or_buffer, dtype=str)
    else:
        df = pd.read_csv(path_or_buffer, dtype=str)

    heuristic = {}
    date_methods = {}
    for col in df.columns:
        role, conf = _heuristic_role(col, df[col])
        heuristic[col] = (role, conf, "heuristic")
        if role == "date":
            _, method = parse_dates_robust(df[col])
            date_methods[col] = method

    roles = _llm_confirm_roles(df, heuristic)

    # apply parsing based on final roles
    out = df.copy()
    for col, (role, conf, reason) in roles.items():
        if role == "date":
            parsed, method = parse_dates_robust(df[col])
            out[col] = parsed
            date_methods[col] = method
        elif role in ("amount", "accident_period", "development_period"):
            out[col] = pd.to_numeric(df[col].astype(str).str.replace(",", "", regex=False), errors="coerce")

    low_conf = [c for c, (role, conf, reason) in roles.items() if conf < 0.65]

    return IngestResult(data=out, roles=roles, date_parse_methods=date_methods, low_confidence_columns=low_conf)
