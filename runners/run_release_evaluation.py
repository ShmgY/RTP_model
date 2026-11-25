"""Run notebook 04's readouts and activity analysis in a terminal process.

The code cells are executed from the notebook itself, so the terminal and
interactive routes use the same model selection, metrics and table logic.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
from pathlib import Path

from run_release_task import ROOT, _session

NOTEBOOK = ROOT / "04_readout_and_activity_evaluation.ipynb"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", type=Path, required=True)
    parser.add_argument(
        "--associative-only", action="store_true",
        help="Run only input preparation/resolution and the Table III associative readout cell.",
    )
    args = parser.parse_args()
    session = _session(args.session)
    os.chdir(ROOT)
    os.environ.setdefault("MPLBACKEND", "Agg")
    cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    namespace: dict = {
        "__name__": "__main__", "__file__": str(NOTEBOOK),
        "importlib": importlib,
    }
    # Cell 19 performs the current Table III associative fit. Cell 16 is the
    # separate Table IV activity analysis, so provide its one shared window
    # value directly instead of executing that unrelated analysis.
    associative_setup_cells = {1, 3, 5, 7, 19}
    for index, cell in enumerate(cells):
        if args.associative_only and index not in associative_setup_cells:
            continue
        if cell["cell_type"] != "code" or not cell["source"]:
            continue
        if args.associative_only and index == 19:
            from rtp_release.readout_window import load_rtp_readout_window
            namespace["rtp_readout_window_ms"] = load_rtp_readout_window(
                ROOT / "config" / "rtp_frontend_configs.json",
            )
        print(f"04 evaluation: cell {index} starting", flush=True)
        code = "".join(cell["source"])
        exec(compile(code, f"{NOTEBOOK}:cell_{index}", "exec"), namespace)
        if "RTP_RUN_ROOT, RTP_RUN_STATE = prepare_notebook_run(" in code:
            # Pin the upstream folders to the same session used by the arrays.
            namespace.update({
                "RTP_RUN_ROOT": Path(session["roots"]["rtp"]),
                "BPTT_RUN_ROOT": Path(session["roots"]["bptt"]),
                "RANDOM_PROJECTION_RUN_ROOT": Path(session["roots"]["projection"]),
            })
            namespace["RTP_OUTPUT_ROOT"] = namespace["RTP_RUN_ROOT"] / "archives"
            namespace["RANDOM_PROJECTION_FEATURE_ROOT"] = (
                namespace["RANDOM_PROJECTION_RUN_ROOT"] / "features" / "random_projection"
            )
        print(f"04 evaluation: cell {index} complete", flush=True)


if __name__ == "__main__":
    main()
