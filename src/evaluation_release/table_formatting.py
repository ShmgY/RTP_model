"""LaTeX/CSV table rendering for the formal RF and RBF-SVM evaluations."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Mapping

from .activity_efficiency import ACTIVITY_METRICS, ACTIVITY_MODELS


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


TABLE_III_ROWS = (
    ("preprocessed_associative", "Preprocessed$^b$ + Assoc.$^a$", True),
    ("random_projection_associative", "Random Proj. + Assoc.$^a$", True),
    ("rtp_small_associative", "RTP-small + Assoc.$^a$", True),
    ("rtp_large_associative", "RTP-large + Assoc.$^a$", True),
    ("cm_snn_bptt", "CM-SNN (BPTT)", False),
    ("fc_snn_bptt", "FC-SNN (BPTT)", False),
)


def render_table_iii(scores: Mapping[str, Mapping[str, Mapping[str, float]]]) -> str:
    """Render Table III with per-dataset bolding and local-learning markers."""
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Test accuracy of frontend representations with the associative readout, and SNNs trained end-to-end with BPTT. Bold values indicate the highest accuracy per dataset.}",
        r"\label{tab:associative-and-bptt}",
        r"\begin{tabular}{llrrr}",
        r"\toprule",
        r"Model & Local learning & HC & Gas Drift & Concentration \\",
        r"\midrule",
    ]
    for row_index, (representation, label, local_learning) in enumerate(TABLE_III_ROWS):
        if row_index == 4:
            lines.append(r"\midrule")
        cells = [label, r"\checkmark" if local_learning else r"$\times$"]
        for dataset_id, _dataset_label in DATASET_COLUMNS:
            try:
                metric = scores[dataset_id][representation]
                mean, std = float(metric["mean"]), float(metric["std"])
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError("Missing Table III metric for " + dataset_id + "/" + representation) from error
            cell = "{0:.2f} $\\pm$ {1:.2f}\\%".format(mean * 100.0, std * 100.0)
            if mean >= max(float(scores[dataset_id][row]["mean"]) for row, _, _ in TABLE_III_ROWS):
                cell = r"\textbf{" + cell + "}"
            cells.append(cell)
        lines.append(" & ".join(cells) + r" \\")
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\vspace{1mm}",
        r"\parbox{0.97\linewidth}{\footnotesize $^a$ Assoc. denotes associative learning from the Spi-Fly model. $^b$ For the preprocessed control, each static feature vector is converted into a Poisson spike sequence using the feature values as firing rates before training the associative readout. $\checkmark$ indicates local associative learning; $\times$ indicates end-to-end BPTT training.}",
        r"\end{table}",
    ])
    return "\n".join(lines) + "\n"


def write_table_iii(
    scores: Mapping[str, Mapping[str, Mapping[str, float]]],
    output_dir: str | Path,
) -> dict[str, Path]:
    """Write Table III as LaTeX and a machine-readable CSV."""
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    tex_path = destination / "table_iii_associative_bptt.tex"
    tex_path.write_text(render_table_iii(scores), encoding="utf-8")
    csv_path = destination / "table_iii_test_accuracy.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("representation", "dataset_id", "mean", "std", "local_learning"))
        for representation, _label, local_learning in TABLE_III_ROWS:
            for dataset_id, _dataset_label in DATASET_COLUMNS:
                metric = scores[dataset_id][representation]
                writer.writerow((representation, dataset_id, metric["mean"], metric["std"], local_learning))
    return {"latex": tex_path, "csv": csv_path}


def render_table_iv(scores: Mapping[str, Mapping[str, Mapping[str, Mapping[str, float]]]]) -> str:
    """Render raw neuron activity with percentages relative to FC-SNN."""
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Held-out neuron activity of the frontends relative to the fully connected SNN.}",
        r"\label{tab:frontend-neuron-activity}",
        r"\begin{tabular}{llrrr}",
        r"\toprule",
        r"Dataset & Activity & RTP-small & CM-SNN & FC-SNN \\",
        r"\midrule",
    ]
    for dataset_index, (dataset_id, dataset_label) in enumerate(DATASET_COLUMNS):
        if dataset_index:
            lines.append(r"\midrule")
        for metric, metric_label, _units in ACTIVITY_METRICS:
            cells = [dataset_label, metric_label]
            for frontend, _frontend_label in ACTIVITY_MODELS:
                try:
                    value = scores[dataset_id][frontend][metric]
                    mean, std = float(value["mean"]), float(value["std"])
                    relative = float(value["relative_mean_percent"])
                except (KeyError, TypeError, ValueError) as error:
                    raise ValueError("Missing Table IV activity for " + dataset_id + "/" + frontend + "/" + metric) from error
                cells.append("{0:.2f} $\\pm$ {1:.2f} ({2:.1f}\\%)".format(mean, std, relative))
            lines.append(" & ".join(cells) + r" \\")
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\vspace{1mm}",
        r"\parbox{0.97\linewidth}{\footnotesize Activity is measured on the held-out test split and averaged over five repetitions. Each cell reports mean $\pm$ sample SD; the percentage in parentheses is relative to the FC-SNN mean for that dataset and activity, which is the 100\% reference. RDA/CD activity is summed across neurons and divided by presentation time; the layer-specific rows are additionally divided by the number of neurons in that layer.}",
        r"\end{table}",
    ])
    return "\n".join(lines) + "\n"


def write_table_iv(
    scores: Mapping[str, Mapping[str, Mapping[str, Mapping[str, float]]]],
    output_dir: str | Path,
) -> dict[str, Path]:
    """Write Table IV activity metrics as LaTeX and CSV."""
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    tex_path = destination / "table_iv_neuron_activity.tex"
    tex_path.write_text(render_table_iv(scores), encoding="utf-8")
    csv_path = destination / "table_iv_neuron_activity.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("dataset_id", "frontend", "metric", "mean", "std", "relative_mean_percent", "relative_std_percent"))
        for dataset_id, _dataset_label in DATASET_COLUMNS:
            for frontend, _frontend_label in ACTIVITY_MODELS:
                for metric, _metric_label, _units in ACTIVITY_METRICS:
                    value = scores[dataset_id][frontend][metric]
                    writer.writerow((
                        dataset_id, frontend, metric, value["mean"], value["std"],
                        value["relative_mean_percent"], value["relative_std_percent"],
                    ))
    return {"latex": tex_path, "csv": csv_path}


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
