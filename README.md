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

The selected variant is recorded in `run_manifest.json`. Use separate output
directories (for example, include `small` or `large` in the path) when running
both variants.

Poisson inputs are generated deterministically by chunk immediately before
simulation; the input rasters are not duplicated on disk. The runner records
the seed-library hash, repetition seed, source signature, and selected RTP
configuration hash in each run manifest.

## BPTT network interface

`src/bptt_release/` contains the GPU BPTT trainer, two trainable networks, and
one fixed random-projection baseline. CM-SNN (`topology_matched`) follows the
selected RTP pair/delay connectivity; FC-SNN (`dense`) uses dense connections
at the same layer widths. Their settings and the training grid are in
`config/bptt_experiment_configs.json`. The same config also defines the fixed
random-projection LIF expansion: its seeded Xavier matrix maps the subnet input
to the selected RTP CD width and is shared across repetitions. BPTT currently
reads a prepared Poisson cache; cache generation and notebook orchestration are
the next pipeline step.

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
and epochs using validation only; it does not evaluate held-out test data.
