"""
Insurance / reinsurance hybrid support: run the same classical reserving
methods on gross, ceded, and net triangles so one workbench covers both a
direct insurer and a reinsurer's book (or a cedant's gross and net views
side by side).
"""
from __future__ import annotations

import pandas as pd

from ..triangle import Triangle
from .chain_ladder import chain_ladder_summary, mack_chain_ladder


def net_triangle(gross: Triangle, ceded: Triangle) -> Triangle:
    """Net = Gross - Ceded, cell by cell, keeping gross's NaN pattern for future cells."""
    net_cum = gross.cumulative - ceded.cumulative.reindex_like(gross.cumulative)
    premium = None
    if gross.premium is not None and ceded.premium is not None:
        premium = gross.premium - ceded.premium
    elif gross.premium is not None:
        premium = gross.premium
    return Triangle(net_cum, premium=premium, name="Net")


def run_gross_ceded_net(gross: Triangle, ceded: Triangle, method: str = "mack_chain_ladder") -> pd.DataFrame:
    """
    Runs the chosen method on gross, ceded, and the derived net triangle,
    and returns one combined DataFrame with a 'basis' column so all three
    can be compared side by side (e.g. to sanity-check that net = gross -
    ceded holds through to the reserve estimate, not just the data).
    """
    net = net_triangle(gross, ceded)
    bases = {"gross": gross, "ceded": ceded, "net": net}

    frames = []
    for basis_name, tri in bases.items():
        if method == "mack_chain_ladder":
            summary = mack_chain_ladder(tri)["summary"]
        else:
            summary = chain_ladder_summary(tri)
        summary = summary.copy()
        summary["basis"] = basis_name
        frames.append(summary)

    combined = pd.concat(frames)
    combined.index.name = "accident_period"
    return combined.reset_index().set_index(["accident_period", "basis"])
