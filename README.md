# Model Release

This repository contains the formal experiment pipeline for the RTP frontends,
connectivity-matched and fully connected SNNs, random projection, readout
evaluation, and the Drosophila learning-curve experiment. The repository holds
the source code, datasets, and canonical experiment configurations. Generated
archives, checkpoints, metrics, tables, figures, Slurm logs, and run sessions
belong under `results/` and are not versioned. A clean clone starts with an
empty results area and can reproduce the runs from the committed inputs.

## Experiment pipeline

| Notebook | Experiment | Depends on | Compute |
| --- | --- | --- | --- |
| `01_rtp_frontends.ipynb` | Prepare the three sensor datasets and run RTP-small and RTP-large frontends for five repetitions. | None | CPU |
| `02_bptt_snn.ipynb` | Build the formal Poisson input caches, train CM-SNN and FC-SNN, export hidden counts, and write Table III test metrics. | None; uses the same prepared sensor sources and RTP configuration | **CUDA GPU required** |
| `03_random_projection.ipynb` | Export random-projection features from the formal BPTT input caches. | The caches and configuration created by 02 | CPU |
| `04_readout_and_activity_evaluation.ipynb` | Run classical readouts, associative readouts, and activity analysis (Tables II–IV). | Completed outputs from 01–03 | CPU |
| `05_dm_figure6_table5.ipynb` | Run the Drosophila learning-curve experiment and produce Figure 6 and Table 5. | None; independent of 01–04 | CPU |

Run 01–03 before 04. Notebook 05 can run independently. Each notebook resolves
the result folder from its formal configuration and input fingerprints, then
loads or resumes compatible work. No run tag is needed. Start Jupyter with the
repository root as its working directory.

## Canonical configurations

All configurations used by notebooks 01–05 are tracked under `config/`:

| Configuration | Used by | Contents |
| --- | --- | --- |
| `dataset_registry.json` | 01–05 | Dataset IDs, source locations, and dataset metadata. |
| `rtp_frontend_configs.json` | 01–04 | Official 1 s RTP parameters, small/large delay grids, and the 500–1000 ms readout window. |
| `formal_poisson_seed_library.json` | 01–04 | Deterministic Poisson input seeds and stream rules. |
| `bptt_experiment_configs.json` | 02–04 | BPTT architecture, simulation, training, and input-window settings. |
| `bptt_preselected_hyperparameters.json` | 02–04 | Frozen per-repetition BPTT hyperparameters used by the formal runs. |
| `random_control_configs.json` | 03–04 | Random-projection and associative-readout settings. |
| `classical_ml_configs.json` | 04 | Classical model grids and feature representations. |
| `dm_figure6_configs.json` | 05 | Drosophila encoder, RTP, associative, Spi-Fly, and BPTT settings. |
| `formal_experiment_seed_library.json` | 03–05 | Formal experiment and generated-data seed definitions. |

`config/figure7_configs.json` supports notebook 06. Tuning sweeps, debugging
configurations, old configurations, and smoke-run artifacts are local-only;
they are excluded from the repository. The formal RTP configuration is
described in [`config/rtp_frontend_configs.md`](config/rtp_frontend_configs.md).
The cross-machine reproducibility policy and the processor-sensitive numeric
paths for notebooks 01–05 are documented in [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md).

## Installation

Use Python 3.10 or newer. Install a PyTorch build compatible with the target
machine first. On a cluster, load the appropriate CUDA-enabled PyTorch module
before installing the project for GPU training. Then install the project and
its notebook/ML dependencies:

```bash
python -m pip install -e '.[ml,notebook]'
```

The notebooks and runners should be launched from this repository directory.
The source is also available through the editable install, so `PYTHONPATH=src`
is not normally needed.

## Run with Jupyter notebooks

Open the notebook files from the repository root and run them in this order:

1. `01_rtp_frontends.ipynb` — CPU; creates or resumes RTP frontend archives.
2. `02_bptt_snn.ipynb` — **select a CUDA-enabled kernel**; trains both SNNs.
3. `03_random_projection.ipynb` — CPU; uses the prepared BPTT caches.
4. `04_readout_and_activity_evaluation.ipynb` — CPU; run after 01–03 complete.
5. `05_dm_figure6_table5.ipynb` — CPU; independent of 01–04.

The notebook cells resolve formal configs from `config/` and write run data
under `results/full_model_release/`. Re-running a cell or reopening a notebook
reuses completed artifacts when the recorded configuration and inputs match.

## Run from the terminal

The terminal runner uses the same formal configurations and result layout as
the notebooks. It creates a session that pins the result folders and config
hashes for a group of jobs. Run this once from the repository root and keep the
printed session path for all jobs in that run:

```bash
SESSION=$(python runners/run_release_task.py init)
printf 'Session: %s\n' "$SESSION"
```

`init` prepares the 15 shared sensor-dataset sources and resolves folders for
RTP, BPTT, random projection, and the Drosophila experiment. If a formal config
changes, create a new session before launching jobs. The runner rejects a
session whose config files no longer match their recorded hashes.

### Run individual tasks directly

These commands run one task in the current shell. Indices are zero-based. Use
`list` to see the mapping from task index to dataset, repetition, variant, or
architecture:

```bash
python runners/run_release_task.py list --stage rtp         # 30 tasks: 3 datasets × 5 repeats × 2 variants
python runners/run_release_task.py list --stage bptt        # 30 tasks: 3 datasets × 5 repeats × 2 architectures
python runners/run_release_task.py list --stage projection  # 15 tasks: 3 datasets × 5 repeats

python runners/run_release_task.py task --session "$SESSION" --stage rtp --index 0
python runners/run_release_task.py task --session "$SESSION" --stage bptt --index 0
python runners/run_release_task.py task --session "$SESSION" --stage projection --index 0
```

Run every task for a stage, then finalize that stage so its reference manifest
and completion marker are written:

```bash
for i in $(seq 0 29); do python runners/run_release_task.py task --session "$SESSION" --stage rtp --index "$i"; done
python runners/run_release_task.py finalize --session "$SESSION" --stage rtp

for i in $(seq 0 29); do python runners/run_release_task.py task --session "$SESSION" --stage bptt --index "$i"; done
python runners/run_release_task.py finalize --session "$SESSION" --stage bptt

for i in $(seq 0 14); do python runners/run_release_task.py task --session "$SESSION" --stage projection --index "$i"; done
python runners/run_release_task.py finalize --session "$SESSION" --stage projection
```

The BPTT commands need a CUDA-enabled PyTorch environment and a visible GPU.
RTP and random projection run on CPU. Projection tasks create or reuse their
own input cache, so they can run independently of the BPTT array. Once RTP,
BPTT, and projection are finalized, run the CPU evaluation:

```bash
python runners/run_release_evaluation.py --session "$SESSION"
```

Run the independent Drosophila workflow on CPU with:

```bash
python runners/run_release_task.py whole --session "$SESSION" --stage dm
```

This runs the analog-to-spiking encoder and RTP frontends at 0.1 ms, archives
CD events on a 5 ms grid, and evaluates RTP-small, RTP-large, Spi-Fly, and
BPTT on the same 1,000-step, 5 s presentation. It writes Figure 6 and Table 5
under the session's Drosophila result folder.

### Submit tasks as Slurm arrays

The array task index is passed through `SLURM_ARRAY_TASK_ID`. The examples use
`sbatch --wrap`, so they do not depend on an additional Slurm script. Adjust
array concurrency, partition, memory, time, and GPU request syntax to the
cluster. Load the site's CUDA-enabled PyTorch module before submitting BPTT.

```bash
mkdir -p results/slurm_logs

RTP_JOB=$(sbatch --parsable --job-name=release-rtp --array=0-29%8 \
  --cpus-per-task=2 --mem=8G --time=08:00:00 \
  --output=results/slurm_logs/%x-%A_%a.out \
  --export=ALL,MODEL_RELEASE_SESSION="$SESSION" \
  --wrap='python runners/run_release_task.py task --session "$MODEL_RELEASE_SESSION" --stage rtp --index "$SLURM_ARRAY_TASK_ID"')

BPTT_JOB=$(sbatch --parsable --job-name=release-bptt --array=0-29%4 \
  --gres=gpu:1 --cpus-per-task=4 --mem=24G --time=08:00:00 \
  --output=results/slurm_logs/%x-%A_%a.out \
  --export=ALL,MODEL_RELEASE_SESSION="$SESSION" \
  --wrap='python runners/run_release_task.py task --session "$MODEL_RELEASE_SESSION" --stage bptt --index "$SLURM_ARRAY_TASK_ID"')

PROJECTION_JOB=$(sbatch --parsable --job-name=release-projection --array=0-14%8 \
  --cpus-per-task=2 --mem=8G --time=08:00:00 \
  --output=results/slurm_logs/%x-%A_%a.out \
  --export=ALL,MODEL_RELEASE_SESSION="$SESSION" \
  --wrap='python runners/run_release_task.py task --session "$MODEL_RELEASE_SESSION" --stage projection --index "$SLURM_ARRAY_TASK_ID"')
```

Finalize each array after it succeeds. The evaluation job waits for all three
finalize jobs, so it sees complete manifests and artifacts:

```bash
RTP_DONE=$(sbatch --parsable --dependency=afterok:"$RTP_JOB" \
  --output=results/slurm_logs/%x-%j.out \
  --wrap="python runners/run_release_task.py finalize --session '$SESSION' --stage rtp")
BPTT_DONE=$(sbatch --parsable --dependency=afterok:"$BPTT_JOB" \
  --output=results/slurm_logs/%x-%j.out \
  --wrap="python runners/run_release_task.py finalize --session '$SESSION' --stage bptt")
PROJECTION_DONE=$(sbatch --parsable --dependency=afterok:"$PROJECTION_JOB" \
  --output=results/slurm_logs/%x-%j.out \
  --wrap="python runners/run_release_task.py finalize --session '$SESSION' --stage projection")

sbatch --dependency=afterok:"$RTP_DONE":"$BPTT_DONE":"$PROJECTION_DONE" \
  --cpus-per-task=4 --mem=16G --time=08:00:00 \
  --output=results/slurm_logs/%x-%j.out \
  --wrap="python runners/run_release_evaluation.py --session '$SESSION'"
```

Submit the independent Drosophila experiment as a CPU job in the same session:

```bash
sbatch --cpus-per-task=4 --mem=32G --time=08:00:00 \
  --output=results/slurm_logs/%x-%j.out \
  --wrap="python runners/run_release_task.py whole --session '$SESSION' --stage dm"
```

The `rtp` array item is one dataset/repetition/variant. The `bptt` item is one
dataset/repetition/architecture and requests one GPU. The `projection` item
is one dataset/repetition. Tasks can be resubmitted with the same session:
matching completed chunks, checkpoints, caches, and feature archives are
reused. Changed configs require a new session and resolve to new result
folders, preserving previous runs locally.

## Data and source files

Raw data paths and dataset IDs are declared in
[`config/dataset_registry.json`](config/dataset_registry.json). Sensor sources
are prepared into `results/prepared_sources/`; they are not part of the Git
checkout. The included Drosophila traces and split are documented in
[`dataset/drosophila_melanogaster_olfactory/README.md`](dataset/drosophila_melanogaster_olfactory/README.md).
Dataset provenance and attribution are in [`DATA_SOURCES.md`](DATA_SOURCES.md).
