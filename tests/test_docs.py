"""Run the code of the vignettes in docs/, so the documentation stays
correct."""
import pathlib
import re

import matplotlib
import pytest

matplotlib.use("Agg")

DOCS = pathlib.Path(__file__).parents[1] / "docs"


@pytest.mark.parametrize("path", sorted(DOCS.glob("*.md")), ids=lambda p: p.name)
def test_vignette_runs(path):
    code = "\n".join(re.findall(r"```python\n(.*?)```", path.read_text(), re.S))
    exec(compile(code, str(path), "exec"), {})
