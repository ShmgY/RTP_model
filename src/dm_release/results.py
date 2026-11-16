"""Render DM Figure 6 and Table 5 from presentation-level seed results."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullFormatter


MODELS = (
    ("rtp_small", "RTP-small + associative", "#98C3E7", "-"),
    ("rtp_large", "RTP-large + associative", "#5583A9", (0, (4.0, 2.0))),
    ("bptt", "BPTT", "#D85B59", "-"),
    ("spifly", "Spi-Fly (random sparse + associative)", "#FFA660", "-"),
)
N_SEEDS = 10
N_EPOCHS = 10


def _read_runs(run_root: Path, model: str) -> list[dict[str, Any]]:
    paths = sorted(
        (run_root / model).glob("seed_*.json"),
        key=lambda path: int(path.stem.rsplit("_", 1)[1]),
    )
    runs = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    if len(runs) != N_SEEDS or [int(run["seed"]) for run in runs] != list(range(N_SEEDS)):
        raise ValueError("Expected seed_0 through seed_9 for " + model)
    if any(len(run.get("test", [])) != N_EPOCHS for run in runs):
        raise ValueError("Each DM model must contain ten held-out epoch scores: " + model)
    if any(len(run.get("test_presentations", [])) != 150 for run in runs):
        raise ValueError("Each DM model must contain 150 held-out presentation scores: " + model)
    return runs


def _read_bptt_pretraining(pretraining_root: Path) -> np.ndarray:
    paths = sorted(
        pretraining_root.glob("seed_*.json"),
        key=lambda path: int(path.stem.rsplit("_", 1)[1]),
    )
    if len(paths) != N_SEEDS:
        raise ValueError("Expected ten BPTT pre-training reference runs")
    values = np.asarray(
        [json.loads(path.read_text(encoding="utf-8"))["test"] for path in paths],
        dtype=float,
    ) * 100.0
    if values.shape != (N_SEEDS,):
        raise ValueError("BPTT pre-training references must have one test score per seed")
    return values


def _format_epoch(values: np.ndarray, *, bold: bool = False) -> str:
    q1, median, q3 = np.percentile(values, [25, 50, 75])
    body = "{0:.1f} [{1:.1f}, {2:.1f}]\\%".format(median, q1, q3)
    return "$\\mathbf{" + body + "}$" if bold else "$" + body + "$"


def _render_table(runs: dict[str, list[dict[str, Any]]]) -> tuple[str, str]:
    lines = [
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\caption{Held-out test accuracy after the first and tenth training epochs on the synthetic Dynamic-Mixture (DM) dataset. Values are median [25th, 75th percentile] across ten random seeds.}",
        r"\label{tab:dm-learning-accuracy}",
        r"\begin{tabular}{lcc}",
        r"\toprule",
        r"Model & Epoch 1 & Epoch 10 \\",
        r"\midrule",
    ]
    rows = (
        ("rtp_small", "RTP-small + associative"),
        ("rtp_large", "RTP-large + associative"),
        ("spifly", r"Spi-Fly$^{*}$"),
        ("bptt", "BPTT"),
    )
    values_for_csv = []
    for model, label in rows:
        epoch_arrays = [
            np.asarray([run["test"][epoch] for run in runs[model]], dtype=float) * 100.0
            for epoch in (0, 9)
        ]
        formatted = [_format_epoch(values, bold=(model == "rtp_large")) for values in epoch_arrays]
        lines.append("{0} & {1} & {2} ".format(label, *formatted) + r"\\")
        values_for_csv.append((model, *epoch_arrays))
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\vspace{2pt}",
        r"\parbox{0.97\linewidth}{\footnotesize $^{*}$Spi-Fly denotes the random sparse frontend followed by the associative learning readout.}",
        r"\end{table}",
    ])
    csv_lines = ["model,epoch_1_median_percent,epoch_1_q25_percent,epoch_1_q75_percent,epoch_10_median_percent,epoch_10_q25_percent,epoch_10_q75_percent"]
    for model, first, last in values_for_csv:
        q1a, meda, q3a = np.percentile(first, [25, 50, 75])
        q1b, medb, q3b = np.percentile(last, [25, 50, 75])
        csv_lines.append("{0},{1:.8f},{2:.8f},{3:.8f},{4:.8f},{5:.8f},{6:.8f}".format(model, meda, q1a, q3a, medb, q1b, q3b))
    return "\n".join(lines) + "\n", "\n".join(csv_lines) + "\n"


def render_figure6_and_table5(
    result_root: str | Path,
    *,
    pretraining_root: str | Path,
) -> dict[str, Path]:
    """Write the learning-curve figure and its epoch 1/10 value table."""
    root = Path(result_root)
    run_root = root / "runs"
    runs = {model: _read_runs(run_root, model) for model, *_ in MODELS}
    bptt_pre = _read_bptt_pretraining(Path(pretraining_root))

    figure_dir = root / "figures"
    table_dir = root / "tables"
    figure_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8.5,
        "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "legend.fontsize": 8, "axes.linewidth": 0.7,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    })
    fig, ax = plt.subplots(figsize=(7.1, 2.175), constrained_layout=False)
    presentations = np.arange(1, 151)
    epoch_positions = np.arange(15, 151, 15)
    pre_x = np.concatenate(([0.5], presentations))
    offsets = (0.90, 0.97, 1.04, 1.11)
    for x in epoch_positions:
        ax.axvline(x, color="#d9dee6", linewidth=0.55, zorder=0)

    handles = []
    for index, (model, label, color, linestyle) in enumerate(MODELS):
        seed_curves = np.asarray([run["test_presentations"] for run in runs[model]], dtype=float) * 100.0
        median = np.median(seed_curves, axis=0)
        q1, q3 = np.percentile(seed_curves, [25, 75], axis=0)
        pre = bptt_pre if model == "bptt" else np.full(N_SEEDS, 100.0 / 18.0)
        pre_q1, pre_median, pre_q3 = np.percentile(pre, [25, 50, 75])
        ax.fill_between(pre_x, np.r_[pre_q1, q1], np.r_[pre_q3, q3], color=color, alpha=0.14, linewidth=0, zorder=1)
        ax.plot(pre_x, np.r_[pre_median, median], color=color, linewidth=1.7, linestyle=linestyle, zorder=3)
        distributions = [pre] + [
            np.asarray([run["test"][epoch] for run in runs[model]], dtype=float) * 100.0
            for epoch in range(N_EPOCHS)
        ]
        positions = np.r_[0.5, epoch_positions] * offsets[index]
        ax.boxplot(
            distributions, positions=positions, widths=positions * 0.06,
            patch_artist=True, showfliers=False, whis=(0, 100), manage_ticks=False,
            boxprops={"facecolor": color, "edgecolor": color, "alpha": 0.58, "linewidth": 0.65},
            whiskerprops={"color": color, "linewidth": 0.7},
            capprops={"color": color, "linewidth": 0.7},
            medianprops={"color": "#202833", "linewidth": 1.05},
        )
        ax.scatter(positions[0], pre_median, s=12, facecolor="white", edgecolor=color, linewidth=0.8, zorder=5)
        handles.append(Line2D([0], [0], color=color, linewidth=1.7, linestyle=linestyle, label=label))

    ax.axhline(100.0 / 18.0, color="#687386", linestyle=(0, (3, 2)), linewidth=0.8, zorder=2)
    ax.text(149, 100.0 / 18.0 + 1.5, "chance", ha="right", va="bottom", color="#687386", fontsize=7.5)
    ax.set_xscale("log")
    ax.set_xlim(0.42, 180)
    ax.set_ylim(0, 100)
    ax.set_xticks([0.5, 1, 10, 100], ["pre", "1", "10", "100"])
    ax.xaxis.set_minor_locator(FixedLocator([2, 3, 4, 5, 6, 7, 8, 9, 20, 30, 40, 50, 60, 70, 80, 90]))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("Test accuracy (%)")
    ax.set_xlabel("Number of presentations of each odor")
    ax.grid(axis="y", color="#e8ebef", linewidth=0.55)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(length=3, width=0.65, color="#596575")
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.02), frameon=False, ncol=2, columnspacing=1.2, handlelength=2.0, borderaxespad=0.0)
    fig.subplots_adjust(left=0.09, right=0.985, bottom=0.15, top=0.82)
    figure_paths = {}
    for extension in ("png", "pdf", "svg"):
        path = figure_dir / ("figure6_dm_learning_curve." + extension)
        fig.savefig(path, dpi=600 if extension == "png" else None, bbox_inches="tight", pad_inches=0.02)
        figure_paths[extension] = path
    plt.close(fig)

    latex, csv_text = _render_table(runs)
    tex_path = table_dir / "table5_dm_test_accuracy.tex"
    csv_path = table_dir / "table5_dm_test_accuracy.csv"
    tex_path.write_text(latex, encoding="utf-8")
    csv_path.write_text(csv_text, encoding="utf-8")
    return {**{"figure_" + key: value for key, value in figure_paths.items()}, "table_latex": tex_path, "table_csv": csv_path}
