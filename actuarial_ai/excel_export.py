"""Excel export for audit-pack style reserving output."""
from __future__ import annotations

import pandas as pd


def export_to_excel(path_or_buffer, sheets: dict):
    """
    sheets: mapping of sheet name -> DataFrame (written as a table) or str
            (written as a one-column commentary sheet, one row per line).
    """
    with pd.ExcelWriter(path_or_buffer, engine="openpyxl") as writer:
        for name, content in sheets.items():
            safe_name = str(name)[:31]
            if isinstance(content, str):
                pd.DataFrame({"Commentary": content.split("\n")}).to_excel(writer, sheet_name=safe_name, index=False)
            elif isinstance(content, pd.DataFrame) and not content.empty:
                content.to_excel(writer, sheet_name=safe_name)
            else:
                pd.DataFrame({"Note": ["No data"]}).to_excel(writer, sheet_name=safe_name, index=False)
