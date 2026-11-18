# Model release

This repository contains the data, configs, and runtime for formal RTP frontend,
BPTT, fixed-feature, associative-learning, and classical-readout experiments.
The main-experiment RTP frontend parameters (`n_subnets=5`) are in
`config/rtp_frontend_configs.json`. The current default simulates 1000 ms and
uses only the 500–1000 ms tail for downstream RTP evaluation: timestamped CD
events become count features for classical ML, and the raw CD raster goes to
associative readout. Each dataset has `small` and `large` variants; they share
the selected neuron parameters and differ only in the pair-delay grid (pair
strides and delay bounds/step).
The prior 1.8 s configuration is retained as
`config/rtp_frontend_configs_1p8s_legacy.json`.

## Install

Use Python 3.10 or newer. Install the PyTorch build that matches the target
machine using the [official selector](https://pytorch.org/get-started/locally/),
then install the unified dependencies and this repository:

```bash
python -m pip install -r requirements.txt
python -m pip install -e .
```

`requirements.txt` contains the dependencies for source, notebook, ML, and
development workflows. Install the repository in editable mode so its
top-level configs and datasets remain available at runtime.
PyTorch is listed as a project dependency; installing it separately first lets
users select the correct CPU/CUDA wheel. A standalone wheel is not a supported
deployment format because runtime configs and datasets are repository assets.
Classical ML evaluation needs the `ml` extra. CUDA is reserved for CM-SNN and
FC-SNN BPTT training. RTP simulation, BPTT cache preparation and feature export,
associative learning, random projection, and classical evaluation run on CPU.
Run from the repository root so relative config paths resolve. The `src/`
layout is installed by pip; setting `PYTHONPATH=src` is also supported.

## Data and seeds

- Raw data paths are listed in `config/dataset_registry.json` and resolve only
  inside `dataset/`.
- `config/formal_poisson_seed_library.json` contains the five formal repetition
  seeds and the deterministic stream-key rules used for Poisson inputs.
- `dataset/hc_odor_dataset/trial_splits.csv` is the fixed HC train/validation/test
  table: 50 trials per odor class in each subset.
- Gas dataset splits and HC-quantile preprocessing are created per repetition
  from the corresponding formal seed.

## Python API

After an editable install, import the data and runner functions from
`rtp_release`. Create one timestamped result directory and write prepared
sources and frontend outputs underneath it:

```python
from pathlib import Path

from rtp_release import (
    create_timestamped_result_dir,
    prepare_formal_dataset_source,
    run_dataset_frontend,
)

run_dir = create_timestamped_result_dir("rtp")
source = run_dir / "preprocessed" / "uci_gas_drift" / "repeat_01.npz"
prepare_formal_dataset_source(
    "uci_gas_drift", repetition_id=1, output_path=source
)
run_dataset_frontend(
    dataset_id="uci_gas_drift",
    source_path=source,
    output_dir=run_dir / "rtp" / "uci_gas_drift" / "repeat_01",
    repetition_id=1,
    config_path=Path("config/rtp_frontend_configs.json"),
    variant="small",  # Change to "large" to run the expanded delay bank.
)
```

The selected variant and an `experiment_snapshot.json` are recorded in each
result directory. The snapshot contains the effective RTP parameters, source
and seed-library hashes and contents, repetition seed, and chunk settings. On
rerun, matching snapshots resume by validating and skipping completed chunks;
a changed or missing snapshot starts a new timestamped sibling directory and
preserves the earlier result. Use separate output directories (for example,
include `small` or `large` in the path) when running both variants.

Poisson inputs are generated deterministically by chunk immediately before
simulation; the input rasters are not duplicated on disk. The runner records
the seed-library hash, repetition seed, source signature, and selected RTP
configuration hash in each run manifest.

Dataset attributions, source versions, and known license information are in
[`DATA_SOURCES.md`](DATA_SOURCES.md). This repository does not yet assign a
license to its original software; see that file before redistributing code or
the bundled HC/Drosophila assets.

## Command-line pipeline

The runners provide a reproducible command-line path for RTP, BPTT, and
classical ML. All generated sources, caches, checkpoints, and evaluation
outputs must live under `results/`.

```bash
python runners/prepare_rtp_source.py --dataset uci_gas_drift --repetition 1 \
  --output results/run_01/preprocessed/uci_gas_drift/repeat_01.npz
python runners/run_rtp_frontend.py --help
python runners/prepare_bptt_cache.py --dataset uci_gas_drift --repetition 1 \
  --output results/run_01/bptt/uci_gas_drift/repeat_01.npz
python runners/train_bptt.py --dataset uci_gas_drift --architecture cm_snn \
  --cache results/run_01/bptt/uci_gas_drift/repeat_01.npz \
  --output results/run_01/training/uci_gas_drift/repeat_01/cm_snn
python runners/export_random_projection.py --dataset uci_gas_drift --repetition 1 \
  --cache results/run_01/bptt/uci_gas_drift/repeat_01.npz \
  --matrix results/run_01/features/uci_gas_drift/projection_matrix.npz \
  --output results/run_01/features/uci_gas_drift/repeat_01_random_projection.npz
python runners/evaluate_classical_ml.py --help
python runners/train_spifly_associative.py --repetition 0 \
  --output results/run_01/features/drosophila/repeat_00_spifly.npz
python runners/run_associative_readout.py --frontend random_projection \
  --source results/run_01/features/uci_gas_drift/repeat_01_random_projection.npz \
  --output results/run_01/associative/uci_gas_drift/repeat_01.json
```

`prepare_bptt_cache.py` creates the formal prepared source when `--source` is
omitted. If the same source was already prepared for RTP, pass it with
`--source` so both frontends use exactly the same row table. Training uses the
formal config grid and validation-only checkpoint selection. The classical ML
runner accepts repeated `--feature REPEAT=PATH` and
`--static-reference REPEAT=PATH` arguments, one for each of repetitions 1–5.
`export_random_projection.py` consumes a BPTT input cache and exports aligned
count features. `train_spifly_associative.py` uses the fixed Drosophila
270/90/90 split and formal seed IDs 0–9, and `run_associative_readout.py` fits
the shared readout on the training partition of a prepared feature source.

Run the repository smoke checks with `python -m unittest discover -s tests -v`.

For the complete multi-dataset Table II and Table III workflow, launch Jupyter
from the repository root and run
[`model_release_experiments.ipynb`](model_release_experiments.ipynb).
It creates the RTP and random-projection archives, writes separate RF and
RBF-SVM tables, fits the four associative readouts, evaluates previously
trained BPTT checkpoints without retraining, and includes the first Table IV
migration for held-out RDA/CD neuron activity and ratios relative to FC-SNN.
`ml_release` contains classical readouts; shared activity summaries and table
formatting live in `evaluation_release`.
Set `MODEL_RELEASE_BPTT_RUN_ROOT` to the completed run directory under
`results/` containing `bptt/cache/` and `bptt/training/`. Tables and per-repeat
metrics are written under the selected `results/table_ii_pipeline/<RUN_TAG>/`
directory.

## BPTT network interface

`src/bptt_release/` contains the GPU BPTT trainer and two trainable networks:
CM-SNN (`topology_matched`) follows the selected RTP pair/delay connectivity;
FC-SNN (`dense`) uses dense connections at the same layer widths. Their
settings and the training grid are in `config/bptt_experiment_configs.json`.
`runners/prepare_bptt_cache.py` builds the formal Poisson cache from a prepared
source archive. It generates the full 1 s Poisson sequence with the same
sample/subnet seed streams as RTP, then stores only the configured 500–1000 ms
window for BPTT. The window is declared in
`config/bptt_experiment_configs.json` and must match the RTP readout window;
cache metadata records both the full simulation duration and cropped interval.
`runners/train_bptt.py` starts validation-selected training for either architecture.

Random-control frontends live separately in `src/random_control_release/`.
The random-projection LIF expansion maps the subnet input to the selected RTP
CD width using a seeded Xavier matrix, shared across repetitions. The Spi-Fly
path uses a fixed random sparse input projection and lateral inhibition, then
updates only its associative hidden-to-output weights. Its implementation and
dataset loader are in `spifly_associative.py` and `drosophila_dataset.py`. The
included Drosophila melanogaster olfactory dataset and fixed split are under
`dataset/drosophila_melanogaster_olfactory/`. Settings are in
`config/random_control_configs.json`; official data-generation and model
repetition seeds are in `config/formal_experiment_seed_library.json`.

The associative readout shares one count-vector interface across four frozen
frontends: preprocessed Poisson input, random projection, RTP (`small` or
`large`), and Drosophila random-sparse hidden counts. Use
`load_associative_features(frontend, path, split_source=...)` to obtain aligned
features, labels, sample IDs, and splits. RTP accepts its run directory and
requires the matching prepared source archive as `split_source`, since RTP
chunks do not duplicate split labels. Poisson rasters are summed over time;
the other sources already contain per-neuron counts.

For Drosophila analog traces, `encode_drosophila_analog_traces(...)` reproduces
the noisy LIF input encoder with an explicit seed. Feed those spikes to
`SpiFlyAssociativeSNN.forward_encoded_spikes(...)` to obtain random-sparse
hidden counts, then pass any frontend's count matrix to
`AssociativeLearningReadout.update(features, labels)` to update its weights;
call the module on features to obtain class scores. The encoder seed and
associative settings are in
`config/random_control_configs.json` and the formal seed library.

Training uses the separate `cuda_graphs.py` accelerator by default. It captures
the fixed-size training forward/backward pass and pads the final partial batch
for replay; validation remains eager to keep GPU memory use bounded. Set
`training.accelerator.enabled` to `false` in the config to disable graph capture.

```python
from bptt_release import load_bptt_experiment_config, build_bptt_model

experiment = load_bptt_experiment_config("hc_odor_dataset")
cm_snn = build_bptt_model(
    experiment.dataset,
    experiment.architectures["cm_snn"]["id"],
    sparse_init_mode=experiment.architectures["cm_snn"]["sparse_init_mode"],
)
fc_snn = build_bptt_model(
    experiment.dataset,
    experiment.architectures["fc_snn"]["id"],
    sparse_init_mode=experiment.architectures["fc_snn"]["sparse_init_mode"],
)
```

`train_and_select_bptt_checkpoint(...)` requires an available CUDA device and a
cache produced from the formal repetition split. It selects hyperparameters
and epochs using validation only; it does not evaluate held-out test data. A
full model, dataset, training-config, and input-cache snapshot is stored with
each run. Matching snapshots reuse a completed checkpoint or continue after
the last fully completed hyperparameter candidate; an interrupted candidate is
restarted from its beginning. A changed or missing snapshot starts a new
timestamped sibling result directory and preserves the earlier run.
`export_bptt_hidden_counts(...)` exports the frozen CM-SNN or FC-SNN CD hidden
counts for the classical ML interfaces.

## Classical ML interface

`src/ml_release/classical_readouts.py` evaluates the configured RBF-SVM and RF
grids on per-repetition feature archives. It accepts preprocessed static rates,
random-projection counts, RTP small/large CD counts (binarized with the
training-only q=0.5 threshold), and CM-SNN/FC-SNN hidden counts. Each archive is
aligned to the static reference table by sample ID before fitting. Grids,
representation keys, and the RTP q=0.5 rule are in
`config/classical_ml_configs.json`; results are written under the caller's
timestamped `results/` directory.
Supply one archive path per repetition for each representation; an RTP runner
directory can be supplied directly and its chunk counts are joined by sample
ID. The evaluation functions require `scikit-learn`.
