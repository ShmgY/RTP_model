# Drosophila melanogaster olfactory dataset

This release contains 475 generated voltage traces: 25 examples for each of 19
odorants, with five receptor channels and 1,000 time steps at 5 ms sampling.
The SFR odorant (ID 0) is excluded from the formal 18-class experiment, leaving
450 samples.

`original/drosophila_melanogaster_olfactory_traces.npz` stores the original
sample order and float64 traces in a portable format. The source generation
parameters and per-odorant random seeds are in
`original/generation_config.json`. `trial_splits.csv` preserves the fixed
270/90/90 train/validation/test split in filtered sample order. Its `raw_row_id`
column maps each retained sample back to the unfiltered 475-row source.
The source archive hash for the fixed split is recorded in
`original/generation_config.json`.

The traces were converted from the project's stored Spi-Fly generated dataset.
The source pickle SHA256 is recorded in the generation config.
