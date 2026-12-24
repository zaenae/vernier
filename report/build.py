"""Build report/vernier.pdf from saved results.  python report/build.py"""
from pathlib import Path

import typst

here = Path(__file__).parent
typst.compile(here / "vernier.typ", output=here / "vernier.pdf", root=here.parent)
