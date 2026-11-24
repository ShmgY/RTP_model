"""Execute Notebook 07's concentration-transfer workflow in a terminal.

This runner executes the notebook's Python cells in order in one shared
namespace. The notebook remains the source of truth, so notebook and terminal
runs use the same configuration, artifact checks, and result-writing logic.
Set ``CONCENTRATION_TRANSFER_MODE=full`` to launch a fresh run; the default
``load`` mode verifies and reports the saved formal run.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "07_concentration_transfer.ipynb"


def main() -> None:
    os.chdir(ROOT)
    if not NOTEBOOK.is_file():
        raise FileNotFoundError(f"Notebook 07 was not found: {NOTEBOOK}")

    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    namespace = {"__name__": "__main__", "__file__": str(NOTEBOOK)}
    code_cells = [
        (index, "".join(cell.get("source", [])))
        for index, cell in enumerate(notebook.get("cells", []))
        if cell.get("cell_type") == "code" and "".join(cell.get("source", [])).strip()
    ]
    print(f"Running Notebook 07 from {ROOT}", flush=True)
    print(
        f"Mode: {os.environ.get('CONCENTRATION_TRANSFER_MODE', 'load')} | "
        f"linear-RDA ablation: {os.environ.get('RTP_LINEAR_RDA_ABLATION_MODE', 'load')}",
        flush=True,
    )
    for index, source in code_cells:
        print(f"Notebook 07 cell {index}: starting", flush=True)
        try:
            exec(compile(source, f"{NOTEBOOK}:cell-{index}", "exec"), namespace)
        except BaseException:
            print(f"Notebook 07 cell {index}: failed", file=sys.stderr, flush=True)
            raise
        print(f"Notebook 07 cell {index}: complete", flush=True)
    print("Notebook 07 completed.", flush=True)


if __name__ == "__main__":
    main()
