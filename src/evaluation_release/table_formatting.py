"""Table formatting helpers and machine-readable CSV output."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Mapping

from .activity_efficiency import ACTIVITY_MODELS


DATASET_COLUMNS = (
    ("hc_odor_dataset", "HC"),
    ("uci_gas_drift", "Gas Drift"),
    ("uci_drift_concentration", "Concentration"),
)
TABLE_ROWS = (
    ("preprocessed_static", "Preprocessed input (static control)"),
    ("random_projection_count", "Random proj. count"),
    ("random_projection_sparse_count", "Random proj. sparse + LI count"),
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
    representations: tuple[str, ...] | list[str] | None = None,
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
    table_rows = _select_table_rows(representations)
    for representation, row_label in table_rows:
        cells = [row_label]
        for dataset_id, _dataset_label in DATASET_COLUMNS:
            metric = _lookup_metric(summaries, dataset_id, representation, family)
            cells.append(
                "--" if metric is None else _format_metric(
                    metric,
                    dagger=(dataset_id == "hc_odor_dataset" and representation == "preprocessed_static"),
                )
            )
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
    *,
    representations: tuple[str, ...] | list[str] | None = None,
) -> dict[str, Path]:
    """Write the machine-readable CSV; notebooks render tables inline."""
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    csv_path = destination / "readout_test_accuracy.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("family", "representation", "dataset_id", "mean", "std"))
        table_rows = _select_table_rows(representations)
        for family in ("random_forest", "rbf_svm"):
            for representation, _ in table_rows:
                for dataset_id, _ in DATASET_COLUMNS:
                    metric = _lookup_metric(summaries, dataset_id, representation, family)
                    writer.writerow((
                        family, representation, dataset_id,
                        "" if metric is None else metric["mean"],
                        "" if metric is None else metric["std"],
                    ))
    return {"csv": csv_path}


def _select_table_rows(
    representations: tuple[str, ...] | list[str] | None,
) -> tuple[tuple[str, str], ...]:
    if representations is None:
        return TABLE_ROWS
    requested = tuple(dict.fromkeys(str(name) for name in representations))
    known = {name: label for name, label in TABLE_ROWS}
    unknown = [name for name in requested if name not in known]
    if unknown:
        raise ValueError("Unknown Table II representations: " + ", ".join(unknown))
    rows = tuple((name, known[name]) for name, _label in TABLE_ROWS if name in requested)
    return rows


def _lookup_metric(
    summaries: Mapping[str, Mapping[str, Mapping[str, Any]]],
    dataset_id: str,
    representation: str,
    family: str,
) -> Mapping[str, Any] | None:
    try:
        return summaries[dataset_id][representation]["aggregate"][family]["test_accuracy"]
    except KeyError:
        return None


TABLE_III_ROWS = (
    ("preprocessed_associative", "Preprocessed$^b$ + Assoc.$^a$", True),
    ("random_projection_dense_associative", "Random Proj. dense + Assoc.$^a$", True),
    ("random_projection_sparse_associative", "Random Proj. sparse + LI + Assoc.$^a$", True),
    ("rtp_small_associative", "RTP-small + Assoc.$^a$", True),
    ("rtp_large_associative", "RTP-large + Assoc.$^a$", True),
    ("cm_snn_hidden_raster_associative", "CM-SNN hidden raster + Assoc.$^a$", True),
    ("fc_snn_hidden_raster_associative", "FC-SNN hidden raster + Assoc.$^a$", True),
)


def render_table_iii(scores: Mapping[str, Mapping[str, Mapping[str, float]]]) -> str:
    """Render associative-readout results with per-dataset bolding."""
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Test accuracy of seven frontend representations with the Spi-Fly associative readout. Bold values indicate the highest accuracy per dataset.}",
        r"\label{tab:associative-readout}",
        r"\begin{tabular}{llrrr}",
        r"\toprule",
        r"Frontend & Learning rule & HC & Gas Drift & Concentration \\",
        r"\midrule",
    ]
    for representation, label, local_learning in TABLE_III_ROWS:
        cells = [label, r"\checkmark" if local_learning else r"$\times$"]
        for dataset_id, _dataset_label in DATASET_COLUMNS:
            metric = scores.get(dataset_id, {}).get(representation)
            if metric is None:
                cells.append("--")
                continue
            mean, std = float(metric["mean"]), float(metric["std"])
            cell = "{0:.2f} $\\pm$ {1:.2f}\\%".format(mean * 100.0, std * 100.0)
            available_means = [
                float(scores[dataset_id][row]["mean"])
                for row, _, _ in TABLE_III_ROWS
                if scores.get(dataset_id, {}).get(row) is not None
            ]
            if available_means and mean >= max(available_means):
                cell = r"\textbf{" + cell + "}"
            cells.append(cell)
        lines.append(" & ".join(cells) + r" \\")
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\vspace{1mm}",
        r"\parbox{0.97\linewidth}{\footnotesize $^a$ Assoc. denotes associative learning from the Spi-Fly model. $^b$ For the preprocessed control, each static feature vector is converted into a Poisson spike sequence using the feature values as firing rates before training the associative readout. All rows use the same local associative learning rule.}",
        r"\end{table}",
    ])
    return "\n".join(lines) + "\n"


def write_table_iii(
    scores: Mapping[str, Mapping[str, Mapping[str, float]]],
    output_dir: str | Path,
) -> dict[str, Path]:
    """Write Table III as a machine-readable CSV; notebooks render it inline."""
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    csv_path = destination / "table_iii_test_accuracy.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("representation", "dataset_id", "mean", "std", "local_learning"))
        for representation, _label, local_learning in TABLE_III_ROWS:
            for dataset_id, _dataset_label in DATASET_COLUMNS:
                metric = scores.get(dataset_id, {}).get(representation)
                writer.writerow((
                    representation, dataset_id,
                    "" if metric is None else metric["mean"],
                    "" if metric is None else metric["std"],
                    local_learning,
                ))
    return {"csv": csv_path}


def render_table_iv(scores: Mapping[str, Mapping[str, Mapping[str, Mapping[str, float]]]]) -> str:
    """Render Table IV percentages relative to the FC-SNN reference."""
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Relative activity of the frontends across datasets, normalized within each dataset to the FC-SNN. RTP is shown with both implementations, the dense and sparse random-projection frontends, and the connectivity-matched SNN. The FC-SNN is the 100\% reference. RDA-equivalent and CD-equivalent columns report per-neuron activity relative to the corresponding FC-SNN layer; single-layer random projections have no RDA-equivalent layer. Total reports frontend activity relative to the FC-SNN total.}",
        r"\label{tab:frontend-neuron-activity}",
        r"\begin{tabular}{llrrr}",
        r"\toprule",
        r"Dataset & Frontend & \multicolumn{2}{c}{Per-neuron activity} & \shortstack{Total activity\\(\% of FC-SNN total)} \\",
        r" & & \multicolumn{2}{c}{(\% of FC-SNN layer)} & \\",
        r"\cmidrule(lr){3-4}",
        r" & & RDA-eq. & CD-eq. & \\",
        r"\midrule",
    ]
    for dataset_index, (dataset_id, dataset_label) in enumerate(DATASET_COLUMNS):
        if dataset_index:
            lines.append(r"\midrule")
        for frontend_index, (frontend, frontend_label) in enumerate(ACTIVITY_MODELS[:-1]):
            try:
                rda = float(scores[dataset_id][frontend]["R_RDA_per_neuron_per_s"]["relative_mean_percent"])
                cd = float(scores[dataset_id][frontend]["R_CD_per_neuron_per_s"]["relative_mean_percent"])
                total = float(scores[dataset_id][frontend]["R_soma_per_s"]["relative_mean_percent"])
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError("Missing Table IV activity for " + dataset_id + "/" + frontend) from error
            dataset_cell = dataset_label if frontend_index == 0 else ""
            cells = (
                dataset_cell, frontend_label,
                ("N/A" if frontend.startswith("random_projection_") else _format_activity_percent(rda)),
                _format_activity_percent(cd),
                _format_activity_percent(total),
            )
            lines.append(" & ".join(cells) + r" \\")
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\vspace{1mm}",
        r"\parbox{0.97\linewidth}{\footnotesize Activity is measured on the held-out test split and averaged over five repetitions. FC-SNN is the 100\% reference within each dataset. RDA/CD-equivalent activity is the per-neuron firing rate relative to the corresponding FC-SNN layer; RDA-equivalent activity is not applicable to the single-layer random projections. Total activity is frontend spike activity relative to the FC-SNN total.}",
        r"\end{table}",
    ])
    return "\n".join(lines) + "\n"


def _format_activity_percent(value: float) -> str:
    """Match the paper table precision: two decimals below 1%, one otherwise."""
    return "{0:.2f}".format(value) if value < 1.0 else "{0:.1f}".format(value)


def write_table_iv(
    scores: Mapping[str, Mapping[str, Mapping[str, Mapping[str, float]]]],
    output_dir: str | Path,
) -> dict[str, Path]:
    """Write Table IV activity metrics as CSV; notebooks render it inline."""
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    csv_path = destination / "table_iv_neuron_activity.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("dataset_id", "frontend", "rda_equivalent_percent", "cd_equivalent_percent", "total_activity_percent"))
        for dataset_id, _dataset_label in DATASET_COLUMNS:
            for frontend, _frontend_label in ACTIVITY_MODELS:
                if frontend == "fc_snn_bptt":
                    continue
                writer.writerow((
                    dataset_id, frontend,
                    ("N/A" if frontend.startswith("random_projection_") else
                     scores[dataset_id][frontend]["R_RDA_per_neuron_per_s"]["relative_mean_percent"]),
                    scores[dataset_id][frontend]["R_CD_per_neuron_per_s"]["relative_mean_percent"],
                    scores[dataset_id][frontend]["R_soma_per_s"]["relative_mean_percent"],
                ))
    return {"csv": csv_path}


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
