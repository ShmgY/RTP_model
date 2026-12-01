# Model Release

This repository contains the formal experiment pipeline for the RTP frontends,
connectivity-matched and fully connected SNNs, random projections, associative
readouts, activity analysis, Drosophila learning curves, RTP subnet-count
variation, and concentration transfer. Source code, datasets, and experiment
configurations are tracked here. Generated archives, checkpoints, metrics,
tables, figures, Slurm logs, and run sessions are stored under `results/` and
are not versioned.

## Experiment map

| Notebook | Experiment | Dependencies | Compute |
| --- | --- | --- | --- |
| `01_rtp_frontends.ipynb` | Prepare the three static sensor datasets and run RTP-small and RTP-large for five repetitions. RTP simulates each sample for 1 s; downstream features use the 500–1000 ms window. | None | CPU |
| `02_bptt_snn.ipynb` | Train CM-SNN and FC-SNN on the same static datasets and partitions; report end-to-end test accuracy and export hidden-layer counts. | None | **CUDA GPU required** |
| `03_random_projection.ipynb` | Generate dense random-projection counts and sparse-projection counts with lateral inhibition. | Reuses the formal Poisson input caches from 02 | CPU |
| `04_readout_and_activity_evaluation.ipynb` | Run count and q=0.5 binary RF/RBF-SVM readouts, relative firing-activity analysis, and associative learning for seven frontends. | Completed outputs from 01–03 | CPU |
| `05_dm_figure6_table5.ipynb` | Run the independent 18-class Drosophila melanogaster olfactory learning experiment (Figure 6 and Table 5). | Independent of 01–04 | CPU |
| `06_rtp_subnet_count_figure7.ipynb` | Compare RTP with N = 1, 3, 5, and 8 timing subnetworks and evaluate perturbation performance (Figure 7). | Independent of 01–05 | CPU |
| `07_concentration_transfer.ipynb` | Evaluate gas-class recognition across three concentration ranges using RTP-small, dense random projection, sparse random projection with lateral inhibition, and a paired linear-RDA RTP ablation. | Independent concentration-transfer protocol | CPU |

For the static-dataset pipeline, run 01–03 before 04. Notebook 02 uses the same
prepared sources and data partitions as 01; its BPTT input is the corresponding
500–1000 ms slice of the 1 s Poisson sequence. Notebook 03 reuses those formal
Poisson input caches. Notebook 04 consumes the saved outputs and contains three
blocks:

1. Conventional RF/RBF-SVM evaluation on count features and q=0.5 binary
   features, with thresholds fit from positive training counts only.
2. Relative firing-activity analysis for the RTP, random-projection, and SNN
   frontends.
3. Spi-Fly associative evaluation for preprocessed input, dense and sparse
   random projection, RTP-small, RTP-large, CM-SNN hidden raster, and FC-SNN
   hidden raster. Weight updates use integrated spike counts; validation and
   test inference use time-resolved 0.1 ms rasters. Existing compatible raster
   archives are reused; a clean run replays missing sparse-projection and SNN
   rasters from the saved Notebook 02/03 inputs, counts, matrices, and checkpoints.

Notebooks 05, 06, and 07 are separate experiments and do not require the
completed outputs from 01–04. Notebook 05 simulates the full DM trace at 0.1 ms
and archives CD events on a 5 ms grid. Notebook 06 uses the formal five
repetitions for each of four subnet counts. Notebook 07 trains on one of three
equal-width concentration ranges — [10, 50], (50, 90], or (90, 130] — and
reports held-out in-range accuracy and pooled out-of-range inference accuracy
for RF and RBF-SVM. Its three main frontends are RTP-small CD counts, dense
random projection, and sparse random projection with lateral inhibition; the
linear-RDA RTP condition is a paired recovery-law ablation.

The first six notebooks resolve result folders from configurations and input
fingerprints and reuse compatible saved artifacts. Notebook 07 has a separate
result directory and explicit load, extension, and full-run modes. Start Jupyter
with the repository root as its working directory.

## Configurations

Formal configurations live under `config/`:

| Configuration | Used by | Contents |
| --- | --- | --- |
| `dataset_registry.json` | 01–06 | Static dataset IDs, source locations, and metadata. |
| `rtp_frontend_configs.json` | 01–04, 06–07 | Formal RTP parameters, delay grids, and readout windows. |
| `formal_poisson_seed_library.json` | 01–04, 06–07 | Deterministic Poisson input seeds and stream rules. |
| `bptt_experiment_configs.json` | 02–04 | BPTT architecture, simulation, training, and input-window settings. |
| `bptt_preselected_hyperparameters.json` | 02–04 | Frozen per-repetition BPTT hyperparameters. |
| `random_control_configs.json` | 03–04, 07 | Random-projection and associative-readout settings. |
| `classical_ml_configs.json` | 04, 07 | RF and RBF-SVM model grids and evaluation settings. |
| `classical_ml_q50_controls.json` | 04 | Count-to-binary q=0.5 control representations and evaluation settings. |
| `classical_ml_sparse_projection.json` | 04 | Sparse random-projection count readout settings. |
| `dm_figure6_configs.json` | 05, 07 | DM experiment and the Spi-Fly random-sparse frontend settings used by 07. |
| `figure7_configs.json` | 06 | Calibrated subnet-count conditions and per-N gains. |
| `concentration_transfer_random_sparse.json` | 07 | Sparse-projection settings for concentration transfer. |
| `formal_experiment_seed_library.json` | 03–05, 07 | Formal experiment and generated-data seeds. |

Tuning and debugging configurations are kept separate from the formal
configurations. The RTP parameter reference is in
[`config/rtp_frontend_configs.md`](config/rtp_frontend_configs.md). The
cross-machine reproducibility policy and processor-sensitive numeric paths are
in [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md).

## Installation

The reference experiments used Python 3.11.3 and the package versions listed
in [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md). The project metadata and
`requirements.txt` pin these direct dependencies. Use Python 3.11; Python 3.10
is not compatible with the pinned scikit-learn and Matplotlib versions.

Create and activate a new Python 3.11 environment, then pin pip to the version
used for the reference runs:

```bash
python3.11 -m venv RTPenv
source RTPenv/bin/activate
python -m pip install --upgrade pip==26.3
```

Install PyTorch 2.1.2 with a build compatible with the target machine into this
environment. The cluster experiments used
`PyTorch/2.1.2-foss-2023a-CUDA-12.1.1`; on a local CPU or CUDA machine, select
the matching PyTorch 2.1.2 build from [the PyTorch installation
selector](https://pytorch.org/get-started/locally/). When using the cluster
module, load it before creating the environment and use
`python3.11 -m venv --system-site-packages RTPenv` so the environment can see
the module's PyTorch installation.

Then install the project and its ML, notebook, and simulation dependencies:

```bash
python -m pip install -e '.[ml,notebook,simulation]'
python -m ipykernel install --user --name RTPenv
```

If editable installation fails while checking `build_editable`, before any
project files are loaded, and the traceback ends with an
`AssertionError` mentioning `distutils/core.py`, this is a conflict between
the active Python environment and setuptools' distutils shim. On macOS or
Linux, retry that command with setuptools' stdlib distutils compatibility
mode enabled for this invocation:

```bash
SETUPTOOLS_USE_DISTUTILS=stdlib python -m pip install -e '.[ml,notebook,simulation]'
```

On PowerShell, use:

```powershell
$env:SETUPTOOLS_USE_DISTUTILS = 'stdlib'
python -m pip install -e '.[ml,notebook,simulation]'
Remove-Item Env:SETUPTOOLS_USE_DISTUTILS
```

The message `pip_system_certs: ERROR: truststore not available` can also be
printed by a `pip-system-certs` installation in the Python environment. It is
not emitted by this project; the `distutils/core.py` assertion is the failure
that stops the editable build. If the retry still fails, create a fresh virtual
environment with the intended Python interpreter and install from there. Keep
any organization-specific certificate configuration required for package
downloads.

## Run with Jupyter

Open the notebooks from the repository root. Don't forget to select the environment's kernel (`RTPenv` in the example above). For the static-dataset experiments,
run:

1. `01_rtp_frontends.ipynb` — CPU RTP frontend archives.
2. `02_bptt_snn.ipynb` — CUDA-enabled kernel; BPTT training and hidden counts.
3. `03_random_projection.ipynb` — CPU dense and sparse projection features.
4. `04_readout_and_activity_evaluation.ipynb` — CPU downstream evaluation after 01–03.

Then run any independent experiment as needed:

- `05_dm_figure6_table5.ipynb` — DM learning curves.
- `06_rtp_subnet_count_figure7.ipynb` — subnet-count/perturbation study.
- `07_concentration_transfer.ipynb` — concentration transfer and RDA ablation.

The notebooks load formal settings from `config/` and save generated results
under `results/`. Compatible completed results are reused when the recorded
configuration and inputs match. Notebook 07 defaults to loading its saved run;
set `CONCENTRATION_TRANSFER_MODE=full` before starting the kernel to run a new
complete experiment.

## Run from the terminal

The terminal entry points use the same experiment code and result layout as the
notebooks. For stages 01–06, initialize a session once from the repository root
and reuse its path for all commands:

```bash
SESSION=$(python runners/run_release_task.py init)
printf 'Session: %s\n' "$SESSION"
```

List and run individual tasks (indices are zero-based):

```bash
python runners/run_release_task.py list --stage rtp         # 30: 3 datasets × 5 repeats × 2 variants
python runners/run_release_task.py list --stage bptt        # 30: 3 datasets × 5 repeats × 2 architectures
python runners/run_release_task.py list --stage projection  # 15: 3 datasets × 5 repeats (dense)
python runners/run_release_task.py list --stage sparse_projection  # 15: sparse + lateral inhibition
python runners/run_release_task.py list --stage figure7     # 60: 3 datasets × 5 repeats × 4 subnet counts

python runners/run_release_task.py task --session "$SESSION" --stage rtp --index 0
python runners/run_release_task.py task --session "$SESSION" --stage bptt --index 0
python runners/run_release_task.py task --session "$SESSION" --stage projection --index 0
python runners/run_release_task.py task --session "$SESSION" --stage sparse_projection --index 0
python runners/run_release_task.py task --session "$SESSION" --stage figure7 --index 0
```

BPTT requires a CUDA-enabled PyTorch environment and a visible GPU. RTP, both
projection stages, and Figure 7 tasks run on CPU. After the RTP, BPTT, dense
projection, and sparse-projection tasks complete, finalize their manifests, then
run the same three-block
evaluation used by Notebook 04:

```bash
python runners/run_release_task.py finalize --session "$SESSION" --stage rtp
python runners/run_release_task.py finalize --session "$SESSION" --stage bptt
python runners/run_release_task.py finalize --session "$SESSION" --stage projection
python runners/run_release_task.py finalize --session "$SESSION" --stage sparse_projection
python runners/run_release_evaluation.py --session "$SESSION"
```

Run the independent Notebook 05 or 06 experiment as a complete terminal job:

```bash
python runners/run_release_task.py whole --session "$SESSION" --stage dm
python runners/run_release_task.py whole --session "$SESSION" --stage figure7
```

Notebook 07 is also runnable without Jupyter. The runner executes its notebook
code cells in order in one Python process, so it uses the same configuration,
artifact validation, parallel CPU workers, and result-writing code:

```bash
# Verify and report the saved formal run (default)
python runners/run_concentration_transfer.py

# Launch a fresh complete experiment, including the paired linear-RDA ablation
CONCENTRATION_TRANSFER_MODE=full RTP_LINEAR_RDA_ABLATION_MODE=run \
  python runners/run_concentration_transfer.py

# Reuse the already-saved linear-RDA ablation
CONCENTRATION_TRANSFER_MODE=full RTP_LINEAR_RDA_ABLATION_MODE=load \
  python runners/run_concentration_transfer.py
```

Notebook 07's default `load` mode expects the saved run and exports to exist.
Use `CONCENTRATION_TRANSFER_MODE=extend_random_sparse` to extend the configured
saved run, or `CONCENTRATION_TRANSFER_MODE=full` to create a fresh run folder.
The optional linear-RDA ablation is independently controlled by
`RTP_LINEAR_RDA_ABLATION_MODE=run`.

## Slurm

The task runner supports Slurm arrays for the independent RTP, BPTT, dense and
sparse-projection, and Figure 7 conditions. For example, after initializing `SESSION` above:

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

SPARSE_PROJECTION_JOB=$(sbatch --parsable --job-name=release-sparse-projection --array=0-14%8 \
  --cpus-per-task=2 --mem=8G --time=08:00:00 \
  --output=results/slurm_logs/%x-%A_%a.out \
  --export=ALL,MODEL_RELEASE_SESSION="$SESSION" \
  --wrap='python runners/run_release_task.py task --session "$MODEL_RELEASE_SESSION" --stage sparse_projection --index "$SLURM_ARRAY_TASK_ID"')

FIGURE7_JOB=$(sbatch --parsable --job-name=release-figure7 --array=0-59%8 \
  --cpus-per-task=2 --mem=8G --time=08:00:00 \
  --output=results/slurm_logs/%x-%A_%a.out \
  --export=ALL,MODEL_RELEASE_SESSION="$SESSION" \
  --wrap='python runners/run_release_task.py task --session "$MODEL_RELEASE_SESSION" --stage figure7 --index "$SLURM_ARRAY_TASK_ID"')
```

Each array item is one independent dataset/repetition/variant, architecture,
projection, or subnet-count condition. Tasks can be resubmitted with the same
session; compatible artifacts are reused. The BPTT array requests one GPU per
task. After the RTP, BPTT, dense-projection, and sparse-projection arrays finish, run
the four `finalize` commands above, then run `run_release_evaluation.py` on CPU. Notebook
05 can run as a CPU job with `whole --stage dm`. Notebook 07 can run as one CPU
job using the following command; its feature and classifier stages already
use CPU worker pools:

```bash
CONCENTRATION_TRANSFER_MODE=full RTP_LINEAR_RDA_ABLATION_MODE=run \
  python runners/run_concentration_transfer.py
```

Slurm resource settings should be adjusted to the local cluster policy.

## Data and source files

Raw sensor data paths and dataset IDs are declared in
[`config/dataset_registry.json`](config/dataset_registry.json). Static sensor
sources are prepared under `results/prepared_sources/`. The included
Drosophila traces and split are documented in
[`dataset/drosophila_melanogaster_olfactory/README.md`](dataset/drosophila_melanogaster_olfactory/README.md).
Dataset provenance and attribution are in [`DATA_SOURCES.md`](DATA_SOURCES.md).
