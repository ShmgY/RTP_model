"""Fresh-data RTP subnet-count experiment for Figure 7."""

from __future__ import annotations

import csv
import hashlib
import itertools
import json
import tempfile
from pathlib import Path

import numpy as np

from rtp_release.data import prepare_formal_dataset_source
from rtp_release.poisson_inputs import generate_hc_trial_chunk, generate_sensor_poisson_chunk
from rtp_release.rtp_frontend import RTPFrontendConfig, make_pair_delay_layout, simulate_rtp_frontend
from rtp_release.seed_library import load_seed_library

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "config" / "figure7_configs.json"
RTP_CONFIG_PATH = ROOT / "config" / "rtp_frontend_configs.json"
RESULT_ROOT = ROOT / "results" / "figure7_subnet_count"
SEED_PATH = ROOT / "config" / "formal_poisson_seed_library.json"


def load_config(path: str | Path = CONFIG_PATH) -> dict:
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    if cfg.get("schema") != "rtp_subnet_count_figure7_v1":
        raise ValueError("Unexpected Figure 7 configuration schema")
    if cfg["subnet_counts"] != [1, 3, 5, 8] or cfg["perturbation_levels"] != [0.0, 0.2]:
        raise ValueError("Figure 7 expects N=1,3,5,8 and perturbations 0%,20%")
    return cfg


def _digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _frontend_config(cfg: dict, dataset: str, n_subnets: int) -> RTPFrontendConfig:
    values = dict(cfg["rtp_base_parameters"][dataset]["parameters"])
    n5_gain = float(values["cd_branch_input_pA"])
    factor = float(cfg["gain_factors_relative_to_5_over_N"][dataset][str(n_subnets)])
    values["n_subnets"] = int(n_subnets)
    values["cd_branch_input_pA"] = n5_gain * (5.0 / n_subnets) * factor
    values["pair_strides"] = tuple(values["pair_strides"])
    return RTPFrontendConfig(**values)


def _seeded_normal(seed: int, name: str, size: int) -> np.ndarray:
    state = int(seed) & ((1 << 63) - 1)
    for byte in name.encode("utf-8"):
        state = (state * 1_000_003 + int(byte) + 97_409) & ((1 << 63) - 1)
    return np.random.default_rng(state).standard_normal(size)


def _local_mismatch(config: RTPFrontendConfig, channels: int, sigma: float, seed: int) -> dict[str, np.ndarray] | None:
    if sigma == 0:
        return None
    layout = make_pair_delay_layout(channels, config)
    bases = {
        "rda_threshold_v": (config.rda_threshold_v, channels * config.n_subnets, "rda_neuron"),
        "input_accumulator_increment": (config.input_accumulator_increment, channels * config.n_subnets, "input_to_rda_synapse"),
        "cd_threshold_v": (config.cd_threshold_v, len(layout), "cd_neuron"),
        "cd_branch_a_input_pA": (config.cd_branch_input_pA, len(layout) * config.n_subnets, "cd_branch_synapse"),
        "cd_branch_b_input_pA": (config.cd_branch_input_pA, len(layout) * config.n_subnets, "cd_branch_synapse"),
    }
    output = {}
    for field, (base, size, resource) in bases.items():
        noise = _seeded_normal(seed, resource + "." + field, size)
        values = float(base) * np.maximum(0.0, 1.0 + sigma * noise)
        output[field] = np.maximum(values, np.finfo(np.float64).eps) if base >= 0 else np.minimum(values, -np.finfo(np.float64).eps)
    return output


def _load_source(dataset: str, repetition: int, result_root: Path) -> tuple[Path, dict[str, np.ndarray]]:
    path = result_root / "sources" / dataset / f"repeat_{repetition:02d}.npz"
    prepare_formal_dataset_source(dataset, repetition_id=repetition, output_path=path)
    with np.load(path, allow_pickle=False) as data:
        return path, {key: np.asarray(data[key]) for key in data.files}


def _frontend_archive(cfg: dict, dataset: str, n_subnets: int, repetition: int, sigma: float, source_path: Path, source: dict[str, np.ndarray], force: bool, result_root: Path) -> Path:
    label = "sigma_0" if sigma == 0 else "sigma_0p2"
    output = result_root / "frontends" / dataset / f"n{n_subnets}" / f"repeat_{repetition:02d}" / f"{label}.npz"
    config = _frontend_config(cfg, dataset, n_subnets)
    fingerprint = json.loads(json.dumps({"source_sha256": _digest(source_path), "config": {name: getattr(config, name) for name in config.__dataclass_fields__}, "sigma": sigma, "seed": int(source["repetition_seed"])}))
    if output.is_file() and not force:
        with np.load(output, allow_pickle=False) as saved:
            metadata = json.loads(str(saved["metadata_json"].item()))
            if metadata.get("fingerprint") == fingerprint:
                return output
        raise ValueError(f"Stale Figure 7 archive: {output}; use force=True")

    library = load_seed_library(SEED_PATH)
    repetition_seed = int(source["repetition_seed"])
    n = len(source["sample_ids"])
    counts = []
    chunk_size = int(cfg["input_protocol"]["chunk_size"])
    mismatch = _local_mismatch(config, source["rates_hz"].shape[1], sigma, repetition_seed)
    for start in range(0, n, chunk_size):
        stop = min(n, start + chunk_size)
        if dataset == "hc_odor_dataset":
            chunk = generate_hc_trial_chunk(
                source["rates_hz"][start:stop], source["targets"][start:stop], source["sample_ids"][start:stop],
                source["subset_ids"][start:stop], source["trial_indices"][start:stop], library,
                repetition_id=repetition, n_subnets=n_subnets, duration_ms=config.duration_ms, dt_ms=config.dt_ms,
            )
        else:
            chunk = generate_sensor_poisson_chunk(
                source["rates_hz"][start:stop], source["targets"][start:stop], source["sample_ids"][start:stop], library,
                dataset=dataset, repetition_id=repetition, n_subnets=n_subnets,
                duration_ms=config.duration_ms, dt_ms=config.dt_ms,
            )
        with tempfile.TemporaryDirectory(prefix="figure7_rtp_") as temp:
            result = simulate_rtp_frontend(chunk.rasters, config, cpp_build_directory=Path(temp) / "cpp", local_mismatch=mismatch)
        counts.append(result.cd_counts)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, sample_ids=source["sample_ids"], targets=source["targets"], split_ids=source["split_ids"], cd_counts=np.concatenate(counts), metadata_json=np.asarray(json.dumps({"fingerprint": fingerprint, "dataset": dataset, "n_subnets": n_subnets, "repetition": repetition, "sigma": sigma}, sort_keys=True)))
    return output


def _fit_evaluate(clean: dict, varied: dict, cfg: dict) -> dict:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    split = clean["split_ids"]
    train, validation, test = split == 0, split == 1, split == 2
    settings = cfg["readout"]
    rf_specs = [dict(n_estimators=settings["random_forest"]["n_estimators"], max_features=f, min_samples_leaf=l, max_depth=d) for f, l, d in itertools.product(settings["random_forest"]["max_features"], settings["random_forest"]["min_samples_leaf"], settings["random_forest"]["max_depth"])]
    svm_specs = [{"C": c, "gamma": g} for c, g in itertools.product(settings["rbf_svm"]["c_values"], settings["rbf_svm"]["gamma_values"])]
    results = {}
    seed = int(settings["model_seed"])
    for family, specs in (("RF", rf_specs), ("RBF-SVM", svm_specs)):
        best_score, best_model, best_params = -1.0, None, None
        for i, spec in enumerate(specs):
            if family == "RF":
                model = RandomForestClassifier(**spec, n_jobs=4, random_state=seed + i)
            else:
                model = make_pipeline(StandardScaler(), SVC(kernel="rbf", **spec))
            model.fit(clean["cd_counts"][train], clean["targets"][train])
            score = model.score(clean["cd_counts"][validation], clean["targets"][validation])
            if score > best_score:
                best_score, best_model, best_params = score, model, spec
        results[family] = {
            "selected": best_params,
            "validation_accuracy": float(best_score),
            "accuracy": {"0.0": float(best_model.score(clean["cd_counts"][test], clean["targets"][test])), "0.2": float(best_model.score(varied["cd_counts"][test], varied["targets"][test]))},
        }
    return results


def run_figure7(*, force: bool = False, config_path: str | Path = CONFIG_PATH, result_root: str | Path = RESULT_ROOT) -> dict[str, Path]:
    """Run all configured frontend conditions, RF/SVM evaluations, and Figure 7."""
    cfg = load_config(config_path)
    result_root = Path(result_root)
    result_root.mkdir(parents=True, exist_ok=True)
    rows = []
    for dataset in cfg["datasets"]:
        for repetition in cfg["repetitions"]:
            source_path, source = _load_source(dataset, int(repetition), result_root)
            for n_subnets in cfg["subnet_counts"]:
                archive_by_sigma = {
                    sigma: _frontend_archive(cfg, dataset, int(n_subnets), int(repetition), float(sigma), source_path, source, force, result_root)
                    for sigma in cfg["perturbation_levels"]
                }
                loaded = {}
                for sigma, path in archive_by_sigma.items():
                    with np.load(path, allow_pickle=False) as item:
                        loaded[float(sigma)] = {key: np.asarray(item[key]) for key in ("sample_ids", "targets", "split_ids", "cd_counts")}
                scores = _fit_evaluate(loaded[0.0], loaded[0.2], cfg)
                for family, item in scores.items():
                    for sigma, accuracy in item["accuracy"].items():
                        rows.append({"dataset": dataset, "repetition": repetition, "n_subnets": n_subnets, "readout": family, "sigma": float(sigma), "accuracy": accuracy, "validation_accuracy": item["validation_accuracy"], "selected_parameters": json.dumps(item["selected"], sort_keys=True)})
    tables = result_root / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    summary_path = tables / "figure7_subnet_count_results.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    aggregate_path = tables / "figure7_subnet_count_mean_std.csv"
    grouped = {}
    for row in rows:
        key = (row["dataset"], row["n_subnets"], row["readout"], row["sigma"])
        grouped.setdefault(key, []).append(float(row["accuracy"]))
    with aggregate_path.open("w", newline="", encoding="utf-8") as stream:
        columns = ["dataset", "n_subnets", "readout", "sigma", "repetitions", "mean_accuracy", "std_accuracy"]
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for (dataset, n, readout, sigma), values in sorted(grouped.items()):
            writer.writerow({"dataset": dataset, "n_subnets": n, "readout": readout, "sigma": sigma, "repetitions": len(values), "mean_accuracy": float(np.mean(values)), "std_accuracy": float(np.std(values, ddof=1))})
    figure_path = render_figure7(rows, result_root / "figures")
    return {"figure": figure_path, "table_repetitions": summary_path, "table_mean_std": aggregate_path}


def render_figure7(rows: list[dict], output_dir: Path) -> Path:
    import matplotlib.pyplot as plt

    datasets = (("hc_odor_dataset", "HC"), ("uci_gas_drift", "Gas drift"), ("uci_drift_concentration", "Gas concentration"))
    subnets = (1, 3, 5, 8)
    fig, axes = plt.subplots(1, 3, figsize=(10.0, 3.0), sharey=True)
    for ax, (dataset, title) in zip(axes, datasets):
        all_positions = []
        for family, base in (("RF", 0), ("RBF-SVM", 5)):
            positions = np.arange(4, dtype=float) + base
            all_positions.extend(positions.tolist())
            for sigma, color, marker, ls, label in ((0.0, "#3e78a7", "o", "-", "0% perturbation (reference)"), (0.2, "#7398b5", "D", "--", "20% perturbation")):
                means, stds = [], []
                for n in subnets:
                    values = [float(row["accuracy"]) * 100 for row in rows if row["dataset"] == dataset and row["readout"] == family and int(row["n_subnets"]) == n and float(row["sigma"]) == sigma]
                    means.append(float(np.mean(values)))
                    stds.append(float(np.std(values, ddof=1)))
                x = positions + (0.03 if sigma == 0 else -0.03)
                ax.plot(x, means, color=color, marker=marker, linestyle=ls, markerfacecolor=(color if sigma == 0 else "white"), markeredgecolor=color, linewidth=1.1, markersize=4.2, label=label if ax is axes[0] and family == "RF" else None)
                ax.fill_between(x, np.asarray(means) - stds, np.asarray(means) + stds, color=color, alpha=0.16, linewidth=0)
            ax.text(1.5 + base, -0.18, family, ha="center", va="top", transform=ax.get_xaxis_transform())
        ax.set_xticks(all_positions, [str(n) for n in subnets] * 2)
        ax.set_title(title)
        ax.set_ylim(0, 105)
        ax.grid(axis="y", color="#d9dfe5", linestyle=(0, (2, 2)), linewidth=0.6)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].set_ylabel("Test accuracy (%)")
    fig.legend(loc="upper center", bbox_to_anchor=(0.5, 1.03), ncol=2, frameon=False)
    fig.supxlabel("Number of timing subnetworks N", y=0.02)
    fig.tight_layout(rect=(0, 0.08, 1, 0.88))
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "figure7_rtp_subnet_count.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path
