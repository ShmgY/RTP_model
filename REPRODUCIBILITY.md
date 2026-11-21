# Reproducibility policy for notebooks 01–05

## Policy

`cross_machine_v1` fixes the experiment inputs and all controllable random
choices. A fresh run must use the checked-in dataset artifacts and split files,
the committed experiment configurations, and their documented seeds. Training
order and candidate selection are fixed. BPTT dropout masks are generated from
NumPy `PCG64` using a key made from the candidate seed, epoch, and batch index,
then passed to the model; the mask no longer depends on a CUDA random draw.
Known nondeterministic PyTorch operations now stop BPTT with an error, and TF32
is disabled. The formal random-forest readout is single-threaded.

Changing the BPTT dropout generator changes the masks used by a future training
run. Existing results and tables are deliberately left untouched; they are not
evidence that the new policy has been run or accepted. The BPTT snapshot schema
and classical-readout cache policy include `cross_machine_v1`, so a future run
does not silently resume an older BPTT checkpoint or load an older classical
summary as if it had been produced under this policy.

## Allowed processor-native differences

The following floating-point paths can differ by CPU/GPU architecture, compiler,
or math library even with identical inputs and random streams. Differences can
propagate through threshold comparisons into discrete spikes, selected epochs,
and final accuracy.

| Notebook | Concrete path | Where to inspect |
| --- | --- | --- |
| 01 | Brian2 `cpp_standalone` Euler membrane/current updates and threshold event comparisons; compiler instruction selection and floating-point contraction can change values near threshold. | `src/rtp_release/` frontend simulation; `src/dm_release/experiment.py` encoder path for the shared Brian2 frontend |
| 02 | CUDA dense linear/GEMM operations, sparse `segment_reduce` and gradient reductions, optimizer updates, and LIF/surrogate-spike arithmetic. Strict PyTorch deterministic mode rejects known nondeterministic operations, but does not promise bitwise equality across GPU architectures. | `src/bptt_release/lif_architectures.py`, `src/bptt_release/training.py` |
| 03 | CPU matrix multiplication for random-projection features and threshold/event comparisons after membrane accumulation. The projection matrix itself is seed-generated; arithmetic on the projected values is architecture-sensitive. | `src/random_control_release/`, `src/bptt_release/` |
| 04 | Floating-point preprocessing, SVM kernel/solver arithmetic, forest split impurity calculations, associative-readout reductions, and aggregate table calculations. Serial forest fitting removes scheduling variation, not CPU floating-point differences. | `src/ml_release/classical_readouts.py`, `src/random_control_release/`, `src/evaluation_release/` |
| 05 | Brian2 C++ Euler updates and threshold events; Spi-Fly/BPTT tensor matrix and reduction operations and optimizer arithmetic. Seeded noise and initialized values are fixed by their configured streams, while arithmetic remains processor-sensitive. | `src/dm_release/experiment.py`, `src/dm_release/spifly_bptt.py`, `src/random_control_release/` |

## Environment boundary

For comparisons that are meant to differ only by processor architecture, use
the same Python and exact versions/builds of NumPy, PyTorch, scikit-learn,
Brian2, and the C++ compiler/runtime. `requirements.txt` and `pyproject.toml`
currently specify minimum versions rather than an exact environment lock, so
the repository does **not yet enforce** that environment boundary. CUDA driver,
CUDA runtime, GPU model, compiler flags, CPU model, and BLAS/OpenMP runtime must
be recorded with each run. A versioned lock file must be based on the actual
accepted experiment environment; the developer shell is not a safe source for
that lock.

This is a source-level policy change only. No notebook was run as part of this
change. Establishing that outputs are reproducible still requires one clean
run under `cross_machine_v1` and a comparison on the target processor
architectures. Until then, claim that inputs, splits, seeds, and execution rules
are fixed, and list the processor-sensitive paths above; do not claim that the
new policy has reproduced the existing result files.
