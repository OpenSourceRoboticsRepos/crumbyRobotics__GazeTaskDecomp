"""Run chosen cells of the authors' task_decomp.ipynb, unmodified, by way of a temporary script."""
import json
import os
import runpy
import tempfile

NOTEBOOK = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "task_decomp.ipynb")


def cell(i):
    with open(NOTEBOOK, encoding="utf-8") as f:
        return "".join(json.load(f)["cells"][i]["source"])


def run(parts, init=None):
    """parts: cell numbers (authors' code) or strings (added lines). Returns the resulting globals."""
    text = "\n\n".join(cell(p) if isinstance(p, int) else p for p in parts)
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "cells.py")
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
        return runpy.run_path(path, init_globals=init or {})
