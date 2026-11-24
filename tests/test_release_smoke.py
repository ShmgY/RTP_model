import json
import ast
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bptt_release import load_bptt_experiment_config  # noqa: E402
from bptt_release.lif_architectures import BPTTArchitectureSpec, DENSE, LIFBPTTClassifier  # noqa: E402
from bptt_release.poisson_input_cache import (  # noqa: E402
    BPTTPoissonInputCache,
    _validate_cache,
    load_bptt_poisson_input_cache,
    prepare_bptt_poisson_input_cache,
)
from random_control_release.associative_learning import AssociativeLearningReadout  # noqa: E402
from evaluation_release import render_accuracy_table  # noqa: E402
from rtp_release.poisson_inputs import generate_sensor_poisson_chunk  # noqa: E402
from rtp_release.seed_library import load_seed_library  # noqa: E402


class ReleaseSmokeTests(unittest.TestCase):
    def test_release_configs_resolve_dataset_paths(self):
        for config_path in (ROOT / "config").glob("*.json"):
            json.loads(config_path.read_text(encoding="utf-8"))
        experiment = load_bptt_experiment_config("hc_odor_dataset")
        self.assertEqual(experiment.dataset["N_INPUT_CHANNELS"], 3)
        self.assertGreater(experiment.input["time_steps"], 0)
        registry = json.loads((ROOT / "config/dataset_registry.json").read_text(encoding="utf-8"))
        for entry in registry["datasets"].values():
            self.assertTrue((ROOT / entry["raw_directory"]).is_dir())

    def test_sensor_poisson_generation_is_deterministic_and_aligned(self):
        seeds = load_seed_library(ROOT / "config/formal_poisson_seed_library.json")
        args = dict(
            rates_hz=np.asarray([[100.0, 250.0], [400.0, 600.0]], dtype=np.float32),
            labels=[0, 1], raw_row_ids=[3, 9], library=seeds,
            dataset="uci_gas_drift", repetition_id=1, n_subnets=2,
            duration_ms=2.0, dt_ms=0.1,
        )
        first = generate_sensor_poisson_chunk(**args)
        second = generate_sensor_poisson_chunk(**args)
        self.assertEqual(first.rasters.shape, (2, 2, 2, 20))
        np.testing.assert_array_equal(first.rasters, second.rasters)
        np.testing.assert_array_equal(first.sample_ids, [3, 9])

    def test_bptt_cache_validator_rejects_misaligned_rows(self):
        cache = BPTTPoissonInputCache(
            spikes=np.zeros((3, 4, 5), dtype=np.uint8),
            targets=np.asarray([0, 1, 0]), split_ids=np.asarray([0, 1], dtype=np.int8),
            sample_ids=np.asarray([0, 1, 2]), dataset_id="toy", repetition_id=1,
            split_seed=1, n_subnets=2, n_input_channels=2, dt_ms=0.1,
            time_steps=5, metadata={},
        )
        with self.assertRaisesRegex(ValueError, "split_ids"):
            _validate_cache(cache)

    def test_bptt_cache_preparation_writes_valid_sensor_cache(self):
        seeds = load_seed_library(ROOT / "config/formal_poisson_seed_library.json")
        with tempfile.TemporaryDirectory(dir=ROOT / "results") as temp_dir:
            temp = Path(temp_dir)
            source = temp / "source.npz"
            output = temp / "cache.npz"
            np.savez_compressed(
                source,
                rates_hz=np.asarray([[100.0, 200.0], [150.0, 250.0], [300.0, 400.0]], dtype=np.float32),
                targets=np.asarray([0, 1, 0]), sample_ids=np.asarray([11, 12, 13]),
                split_ids=np.asarray([0, 1, 2], dtype=np.int8),
                split_seed=np.asarray(seeds.split_seed(1), dtype=np.uint32),
            )
            config = SimpleNamespace(
                DATASET_ID="uci_gas_drift", N_INPUT_CHANNELS=2,
                RTP_FRONTEND_CONFIG=SimpleNamespace(n_subnets=1, dt_ms=0.1, duration_ms=1000.0),
                BPTT_INPUT_WINDOW_MS=(999.5, 1000.0),
                BPTT_INPUT_TIME_STEPS=5, input={"normalize_rates": False},
            )
            created = prepare_bptt_poisson_input_cache(
                config, repetition_id=1, source_path=source, output_path=output,
            )
            loaded = load_bptt_poisson_input_cache(output)
            self.assertEqual(created.spikes.shape, (3, 2, 5))
            np.testing.assert_array_equal(loaded.sample_ids, [11, 12, 13])

    def test_associative_readout_updates_and_scores_on_cpu(self):
        model = AssociativeLearningReadout(3, 2)
        features = torch.tensor([[1.0, 2.0, 0.0], [0.0, 1.0, 3.0]])
        labels = torch.tensor([0, 1])
        model.update(features, labels)
        scores = model(features)
        self.assertEqual(tuple(scores.shape), (2, 2))
        self.assertTrue(torch.isfinite(scores).all())
        self.assertEqual(scores.argmax(dim=1).tolist(), [0, 1])

    def test_bptt_hidden_event_export_preserves_count_activity(self):
        spec = BPTTArchitectureSpec(
            dataset_id="toy", architecture=DENSE, n_input_channels=1, n_subnets=1,
            n_inputs=1, n_rda=1, n_cd=2, n_outputs=2, dt_ms=0.1,
            presentation_ms=0.4, tau_mem_ms=1.0, initial_decay=0.9,
            hidden_to_output_dropout=0.0, threshold=0.1, surrogate_lens=0.5,
            surrogate_gamma=0.9, surrogate_scale=15.0, surrogate_height=0.15,
        )
        model = LIFBPTTClassifier(spec).eval()
        with torch.no_grad():
            model.input_to_rda.weight.fill_(1.0)
            model.rda_to_cd.weight.fill_(1.0)
            model.cd_to_output.weight.fill_(1.0)
        inputs = torch.ones((2, 1, 4), dtype=torch.float32)
        _, counts = model.forward_with_layer_counts(inputs)
        event_counts, samples, features, _ = model.forward_with_cd_events(inputs)
        self.assertTrue(torch.equal(event_counts, counts["cd"]))
        reconstructed = np.zeros(tuple(event_counts.shape), dtype=np.int64)
        np.add.at(reconstructed, (samples, features), 1)
        np.testing.assert_array_equal(reconstructed, event_counts.cpu().numpy())

    def test_table_renderer_keeps_rf_and_svm_separate(self):
        summaries = {}
        representations = (
            "preprocessed_static", "random_projection_count", "rtp_cd_small_count",
            "rtp_cd_small_q50", "rtp_cd_large_count", "rtp_cd_large_q50",
            "cm_snn_hidden_count", "fc_snn_hidden_count",
        )
        for dataset_id in ("hc_odor_dataset", "uci_gas_drift", "uci_drift_concentration"):
            summaries[dataset_id] = {}
            for representation in representations:
                summaries[dataset_id][representation] = {
                    "aggregate": {
                        "random_forest": {"test_accuracy": {"mean": 0.8, "std": 0.01}},
                        "rbf_svm": {"test_accuracy": {"mean": 0.7, "std": 0.02}},
                    }
                }
        rf = render_accuracy_table(summaries, family="random_forest")
        svm = render_accuracy_table(summaries, family="rbf_svm")
        self.assertIn("80.00 $\\pm$ 1.00\\%", rf)
        self.assertIn("70.00 $\\pm$ 2.00\\%", svm)
        self.assertIn("RTP-large CD count", rf)

    def test_split_pipeline_notebook_code_cells_parse(self):
        notebooks = (
            "01_rtp_frontends.ipynb",
            "02_bptt_snn.ipynb",
            "03_random_projection.ipynb",
            "04_readout_and_activity_evaluation.ipynb",
            "05_dm_figure6_table5.ipynb",
            "06_rtp_subnet_count_figure7.ipynb",
            "07_concentration_transfer.ipynb",
        )
        for name in notebooks:
            with self.subTest(notebook=name):
                notebook = json.loads((ROOT / name).read_text(encoding="utf-8"))
                code_cells = [
                    cell for cell in notebook["cells"]
                    if cell["cell_type"] == "code" and "".join(cell["source"]).strip()
                ]
                self.assertTrue(code_cells)
                for cell in code_cells:
                    ast.parse("".join(cell["source"]))


if __name__ == "__main__":
    unittest.main()
