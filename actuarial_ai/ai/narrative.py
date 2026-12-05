"""
Generative-AI narrative layer: drafts a plain-language reserve movement /
classical-vs-challenger comparison commentary.

Uses the Anthropic API if ANTHROPIC_API_KEY is set in the environment;
otherwise falls back to a rule-based templated summary so the rest of the
system still runs end-to-end with no API key configured.
"""
from __future__ import annotations

import os

import pandas as pd


def _template_commentary(comparison: pd.DataFrame, materiality: float = 0.10) -> str:
    lines = []
    for idx, row in comparison.iterrows():
        classical = row.get("ultimate_classical")
        ml = row.get("ultimate_ml")
        if pd.isna(classical) or pd.isna(ml) or classical == 0:
            continue
        diff_pct = (ml - classical) / classical
        if abs(diff_pct) >= materiality:
            direction = "higher" if diff_pct > 0 else "lower"
            lines.append(
                f"- Accident period {idx}: ML challenger ultimate is {abs(diff_pct):.1%} {direction} "
                f"than the classical estimate ({ml:,.0f} vs {classical:,.0f}), exceeding the "
                f"{materiality:.0%} materiality threshold and warranting review."
            )
    if not lines:
        return "No accident period shows a classical-vs-challenger divergence beyond the materiality threshold."
    return "Reserve review commentary (templated, no LLM configured):\n" + "\n".join(lines)


def generate_commentary(comparison: pd.DataFrame, materiality: float = 0.10) -> str:
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        return _template_commentary(comparison, materiality)

    try:
        import anthropic

        client = anthropic.Anthropic(api_key=api_key)
        model = os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-5-5")
        table_text = comparison.to_string()
        prompt = (
            "You are drafting a short actuarial reserve review commentary for an "
            "IFRS 17 / general insurance reserving pack. Given the classical "
            "(chain ladder / BF) ultimate loss estimate and an independent machine "
            "learning challenger estimate per accident period below, write 3-5 "
            "concise bullet points flagging any accident period where the two "
            f"estimates diverge by more than {materiality:.0%}, in a professional, "
            "factual tone with no speculation beyond the numbers.\n\n"
            f"{table_text}"
        )
        resp = client.messages.create(
            model=model,
            max_tokens=500,
            messages=[{"role": "user", "content": prompt}],
        )
        return resp.content[0].text
    except Exception as exc:  # network/env dependent; keep the workbench usable offline
        return _template_commentary(comparison, materiality) + f"\n\n(Live AI narrative unavailable: {exc})"
