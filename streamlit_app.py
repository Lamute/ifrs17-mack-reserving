"""
Deployment entry point for Streamlit Community Cloud.

The real app lives at actuarial_ai/app.py and uses absolute imports such as
``from actuarial_ai.triangle import Triangle``. Streamlit Cloud adds the
directory of the *main file* to sys.path[0], so if actuarial_ai/app.py were
set directly as the main file, the actuarial_ai package itself would not be
importable (its own parent directory would be missing from sys.path).

This thin launcher sits at the repository root instead, so sys.path[0] is
the repo root and the actuarial_ai package resolves normally, then it runs
the real app's code in place.

Run with: streamlit run streamlit_app.py
"""
import os
import runpy
import sys

_REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

runpy.run_path(os.path.join(_REPO_ROOT, "actuarial_ai", "app.py"), run_name="__main__")
