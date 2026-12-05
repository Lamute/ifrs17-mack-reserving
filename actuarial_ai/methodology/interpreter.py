"""
Methodology-document interpreter: upload a client/engagement methodology
write-up (the kind of document that says "use chain ladder for attritional
motor claims, Bornhuetter-Ferguson with a 65% ELR for property, risk
adjustment at the 75th percentile confidence level") and get back a
structured, machine-usable config that the reserving engine applies
automatically, per line of business.

This REQUIRES an LLM -- unlike date parsing, there is no reliable
deterministic fallback for reading free-text actuarial methodology, and
this module says so plainly rather than pretending a regex can do it.

The extracted config is always shown to the actuary before use (see
app.py) -- this narrows a document into a reviewable config, it does not
remove the actuary's sign-off on what the config says.
"""
from __future__ import annotations

import json
import os
import re

SUPPORTED_METHODS = ["chain_ladder", "mack_chain_ladder", "bornhuetter_ferguson", "expected_loss_ratio", "cape_cod"]

CONFIG_SCHEMA_DESCRIPTION = """
{
  "lines_of_business": [
    {
      "name": "<LOB name as it appears in the document>",
      "method": "<one of: chain_ladder, mack_chain_ladder, bornhuetter_ferguson, expected_loss_ratio, cape_cod>",
      "expected_loss_ratio": <number between 0 and 3, or null if not specified>,
      "risk_adjustment": {
        "approach": "<percentile | cost_of_capital | other | not_specified>",
        "confidence_level": <number between 0 and 1, or null>,
        "rate": <number, or null, used only for cost_of_capital>
      },
      "notes": "<any caveat or condition mentioned for this LOB, as a short phrase>"
    }
  ],
  "discount_rate_approach": "<short description, or 'not specified'>",
  "unmapped_text": "<any methodology instruction you could not map to the schema above, verbatim or closely paraphrased, so a human can review it>"
}
""".strip()


def _extract_text_from_upload(path_or_buffer, filename: str) -> str:
    name = filename.lower()
    if name.endswith(".docx"):
        import docx  # python-docx

        document = docx.Document(path_or_buffer)
        return "\n".join(p.text for p in document.paragraphs)
    if name.endswith(".pdf"):
        from pypdf import PdfReader

        reader = PdfReader(path_or_buffer)
        return "\n".join((page.extract_text() or "") for page in reader.pages)
    # plain text / markdown / anything else: read as text
    if hasattr(path_or_buffer, "read"):
        raw = path_or_buffer.read()
        return raw.decode("utf-8", errors="ignore") if isinstance(raw, bytes) else raw
    with open(path_or_buffer, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


def extract_methodology_config(doc_text: str) -> dict:
    """
    Sends the methodology document text to the LLM and returns the parsed
    JSON config. Raises RuntimeError with a clear message if no API key is
    configured -- there is no safe automatic fallback for this step.
    """
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError(
            "Methodology interpretation needs an LLM (set ANTHROPIC_API_KEY). "
            "Unlike date parsing or data-quality checks, reading a free-text methodology "
            "document reliably cannot be done with fixed rules, so there is no offline fallback here."
        )

    import anthropic

    client = anthropic.Anthropic(api_key=api_key)
    model = os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-5-5")

    prompt = (
        "You are reading an actuarial reserving methodology document for a general insurance / "
        "reinsurance client. Extract a structured configuration describing the reserving method, "
        "expected loss ratio, and risk adjustment approach for EACH line of business mentioned, "
        f"strictly matching this JSON schema (no prose outside the JSON):\n\n{CONFIG_SCHEMA_DESCRIPTION}\n\n"
        "Only choose a 'method' value from the supported list in the schema comment above. If the "
        "document describes a method not in that list (e.g. an individual claim / machine-learning "
        "method), set method to the closest supported classical method and say so in 'notes', and "
        "also repeat the original instruction in 'unmapped_text' so a human actuary reviews it -- "
        "never silently substitute a method without flagging it. If a value is not stated in the "
        "document, use null. Do not infer values the document does not support.\n\n"
        f"--- METHODOLOGY DOCUMENT ---\n{doc_text}\n--- END DOCUMENT ---"
    )
    resp = client.messages.create(model=model, max_tokens=1500, messages=[{"role": "user", "content": prompt}])
    text = resp.content[0].text.strip()
    text = re.sub(r"^```json|```$", "", text, flags=re.MULTILINE).strip()
    config = json.loads(text)

    for lob in config.get("lines_of_business", []):
        if lob.get("method") not in SUPPORTED_METHODS:
            lob["notes"] = (lob.get("notes") or "") + " [method defaulted to mack_chain_ladder: unsupported/unspecified in engine]"
            lob["method"] = "mack_chain_ladder"
    return config


def load_methodology_config(path_or_buffer, filename: str) -> dict:
    text = _extract_text_from_upload(path_or_buffer, filename)
    return extract_methodology_config(text)


def apply_methodology(config: dict, triangles_by_lob: dict, premiums_by_lob: dict | None = None):
    """
    Dispatches each line of business to the method named in its config entry.
    triangles_by_lob: {lob_name: Triangle}
    premiums_by_lob: {lob_name: pd.Series}, required for bornhuetter_ferguson /
                      expected_loss_ratio / cape_cod.
    Returns {lob_name: (method_used, result_dataframe_or_dict)}.
    """
    from ..methods.chain_ladder import chain_ladder_summary, mack_chain_ladder
    from ..methods.bornhuetter_ferguson import bornhuetter_ferguson, expected_loss_ratio, cape_cod

    premiums_by_lob = premiums_by_lob or {}
    results = {}
    for lob in config.get("lines_of_business", []):
        name = lob["name"]
        method = lob["method"]
        triangle = triangles_by_lob.get(name)
        if triangle is None:
            results[name] = (method, {"error": f"No triangle supplied for line of business '{name}'"})
            continue

        premium = premiums_by_lob.get(name)
        elr = lob.get("expected_loss_ratio")

        if method == "chain_ladder":
            results[name] = (method, chain_ladder_summary(triangle))
        elif method == "mack_chain_ladder":
            results[name] = (method, mack_chain_ladder(triangle)["summary"])
        elif method == "bornhuetter_ferguson":
            if premium is None or elr is None:
                results[name] = (method, {"error": "Bornhuetter-Ferguson needs premium and an expected loss ratio"})
            else:
                results[name] = (method, bornhuetter_ferguson(triangle, premium * elr))
        elif method == "expected_loss_ratio":
            if premium is None or elr is None:
                results[name] = (method, {"error": "Expected Loss Ratio method needs premium and an ELR"})
            else:
                results[name] = (method, expected_loss_ratio(triangle, premium, elr))
        elif method == "cape_cod":
            if premium is None:
                results[name] = (method, {"error": "Cape Cod needs premium"})
            else:
                results[name] = (method, cape_cod(triangle, premium))
        else:
            results[name] = (method, {"error": f"Unsupported method '{method}'"})
    return results
