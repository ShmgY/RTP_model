# RTP model release

This repository contains the raw inputs and minimal runtime needed for the
formal RTP frontend experiments on HC, UCI Gas Drift, and UCI Gas Concentration.
The main-experiment RTP frontend parameters (`n_subnets=5`) are in
`config/rtp_frontend_configs.json`. Each dataset has `small` and `large`
variants; they share the selected neuron parameters and differ only in the
pair-delay grid (pair strides and delay bounds/step).

## Data and seeds

- Raw data paths are listed in `config/dataset_registry.json` and resolve only
  inside `dataset/`.
- `config/formal_poisson_seed_library.json` contains the five formal repetition
  seeds and the deterministic stream-key rules used for Poisson inputs.
- `dataset/hc_odor_dataset/trial_splits.csv` is the fixed HC train/validation/test
  table: 50 trials per odor class in each subset.
- Gas dataset splits and HC-quantile preprocessing are created per repetition
  from the corresponding formal seed.

## Notebook interface

Add `src/` to `sys.path`, then import the data and runner functions from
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

## BPTT network interface

`src/bptt_release/` contains the GPU BPTT trainer and two trainable networks:
CM-SNN (`topology_matched`) follows the selected RTP pair/delay connectivity;
FC-SNN (`dense`) uses dense connections at the same layer widths. Their
settings and the training grid are in `config/bptt_experiment_configs.json`.
BPTT currently reads a prepared Poisson cache; cache generation and notebook
orchestration are the next pipeline step.

Fixed feature frontends live separately in `src/feature_expansion_release/`.
The random-projection LIF expansion maps the subnet input to the selected RTP
CD width using a seeded Xavier matrix, shared across repetitions. The Spi-Fly
path uses a fixed random sparse input projection and lateral inhibition, then
updates only its associative hidden-to-output weights. Its implementation and
dataset loader are in `spifly_associative.py` and `drosophila_dataset.py`. The
included Drosophila melanogaster olfactory dataset and fixed split are under
`dataset/drosophila_melanogaster_olfactory/`. Settings are in
`config/feature_expansion_configs.json`; official data-generation and model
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
`AssociativeLearningReadout.update(features, labels)` and use the returned
class scores for prediction. The encoder seed and associative settings are in
`config/feature_expansion_configs.json` and the formal seed library.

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
