# Cross Machine V1 results

Curated result tables from the completed Cross Machine V1 rerun.

- Run date: 2026-11-21 (UTC)
- Source code revision: `0df5cfe42a5f5e3db3cc49fcf63c17d9acf4c187`
- BPTT Slurm array: `790316` (30 tasks)
- BPTT finalizer: `790321`
- Table IV evaluation: `790353`

## Files

- `table_ii_readout_test_accuracy.csv`: readout accuracy means and standard deviations, including the new BPTT outputs.
- `table_iii_test_accuracy.csv`: combined associative and BPTT test accuracy means and standard deviations.
- `table_iv_neuron_activity.csv`: neuron activity summary.
- `bptt_per_run_test_accuracy.csv`: all 30 BPTT test accuracy records with configuration, input-cache, and checkpoint SHA-256 fingerprints.

The BPTT per-run CSV omits machine-specific filesystem paths. Large generated input caches, model checkpoints, and worker logs are not included in this summary bundle. Full local run artifacts remain under `results/full_model_release/experiments/`.
