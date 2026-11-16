"""LaTeX/CSV table rendering for the formal RF and RBF-SVM evaluations."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Mapping


DATASET_COLUMNS = (
    ("hc_odor_dataset", "HC"),
    ("uci_gas_drift", "Gas Drift"),
    ("uci_drift_concentration", "Concentration"),
)
TABLE_ROWS = (
    ("preprocessed_static", "Preprocessed input (static control)"),
    ("random_projection_count", "Random proj. count"),
    ("rtp_cd_small_count", "RTP-small CD count"),
    ("rtp_cd_small_q50", r"\quad$\hookrightarrow$ binary ($q=0.5$)"),
    ("rtp_cd_large_count", "RTP-large CD count"),
    ("rtp_cd_large_q50", r"\quad$\hookrightarrow$ binary ($q=0.5$)"),
    ("cm_snn_hidden_count", "CM-SNN count"),
    ("fc_snn_hidden_count", "FC-SNN count"),
)


def render_accuracy_table(
    summaries: Mapping[str, Mapping[str, Mapping[str, Any]]],
    *,
    family: str,
    caption: str | None = None,
    label: str | None = None,
) -> str:
    """Render mean ± sample SD of held-out test accuracy as a paper table."""
    if family not in ("random_forest", "rbf_svm"):
        raise ValueError("family must be random_forest or rbf_svm")
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{" + (caption or _default_caption(family)) + "}",
    ]
    if label:
        lines.append(r"\label{" + label + "}")
    lines.extend([
        r"\begin{tabular}{lrrr}",
        r"\toprule",
        r"Representation & HC & Gas Drift & Concentration \\",
        r"\midrule",
    ])
    for representation, row_label in TABLE_ROWS:
        cells = [row_label]
        for dataset_id, _dataset_label in DATASET_COLUMNS:
            try:
                metric = summaries[dataset_id][representation]["aggregate"][family]["test_accuracy"]
            except KeyError as error:
                raise ValueError(
                    "Missing summary for " + dataset_id + "/" + representation + "/" + family
                ) from error
            cells.append(_format_metric(metric, dagger=(dataset_id == "hc_odor_dataset" and representation == "preprocessed_static")))
        lines.append(" & ".join(cells) + r" \\")
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\vspace{1mm}",
        r"\parbox{0.97\linewidth}{\footnotesize $\dagger$ The HC static benchmark uses one averaged response pattern per class, so its static input is deterministic and is not a substantive comparison.}",
        r"\end{table}",
    ])
    return "\n".join(lines) + "\n"


def write_accuracy_tables(
    summaries: Mapping[str, Mapping[str, Mapping[str, Any]]],
    output_dir: str | Path,
) -> dict[str, Path]:
    """Write separate RF and RBF-SVM LaTeX tables plus a machine-readable CSV."""
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    rf = destination / "table_ii_random_forest.tex"
    svm = destination / "table_rbf_svm.tex"
    rf.write_text(
        render_accuracy_table(
            summaries, family="random_forest",
            caption="Classification accuracy with random forest readouts.",
            label="tab:random-forest-readouts",
        ),
        encoding="utf-8",
    )
    svm.write_text(
        render_accuracy_table(
            summaries, family="rbf_svm",
            caption="Classification accuracy with RBF-SVM readouts.",
            label="tab:rbf-svm-readouts",
        ),
        encoding="utf-8",
    )
    csv_path = destination / "readout_test_accuracy.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("family", "representation", "dataset_id", "mean", "std"))
        for family in ("random_forest", "rbf_svm"):
            for representation, _ in TABLE_ROWS:
                for dataset_id, _ in DATASET_COLUMNS:
                    metric = summaries[dataset_id][representation]["aggregate"][family]["test_accuracy"]
                    writer.writerow((family, representation, dataset_id, metric["mean"], metric["std"]))
    return {"random_forest": rf, "rbf_svm": svm, "csv": csv_path}


def _format_metric(metric: Mapping[str, float], *, dagger: bool) -> str:
    mean = 100.0 * float(metric["mean"])
    std = 100.0 * float(metric["std"])
    cell = "{0:.2f} $\\pm$ {1:.2f}\\%".format(mean, std)
    if dagger:
        cell = "{0:.2f}\\%$^\\dagger$".format(mean)
    return cell


def _default_caption(family: str) -> str:
    return "Classification accuracy with {0} readouts.".format(
        "random forest" if family == "random_forest" else "RBF-SVM"
    )
