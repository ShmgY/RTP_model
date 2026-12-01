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

The accepted cluster runs used the reference environment below. The package
versions were read from `/home/20244579/.venvs/model-release-jupyter-gpu` with
the same modules loaded by the checked-in Slurm runners. `pyproject.toml` and
`requirements.txt` pin the direct runtime and notebook dependencies, build
tools, and development helper to these versions.

| Component | Reference version/build |
| --- | --- |
| Python | 3.11.3 |
| pip | 26.3 |
| setuptools | 65.5.0 |
| wheel | 0.40.0 |
| NumPy | 1.25.1 |
| PyTorch | 2.1.2, cluster module `PyTorch/2.1.2-foss-2023a-CUDA-12.1.1` (CUDA 12.1) |
| scikit-learn | 1.9.1 |
| Brian2 | 2.9.0 |
| Matplotlib | 3.11.2 |
| JupyterLab | 4.6.6 |
| ipykernel | 6.29.5 |
| build | 1.6.1 |

The dependency declarations pin direct packages rather than every transitive
wheel. The PyTorch binary remains platform-specific; choose the CPU, CUDA, or
Apple build matching the target machine while keeping version 2.1.2. Python
3.11 is required by the pinned scikit-learn and Matplotlib versions.

For comparisons that are meant to differ only by processor architecture, keep
the same Python and exact package versions/builds, plus the same C++
compiler/runtime. CUDA driver/runtime, GPU model, compiler flags, CPU model, and
BLAS/OpenMP runtime must still be recorded with each run because they can
change floating-point results.

No notebook was run as part of pinning these dependencies. The pins record the
environment used for the accepted cluster runs; they do not establish that the
same outputs have been reproduced on another processor architecture. That
requires a clean run under `cross_machine_v1` and a comparison on the target
architectures. Until then, claim that inputs, splits, seeds, and execution
rules are fixed, and list the processor-sensitive paths above; do not claim
that the pinned environment has reproduced the existing result files on other
machines.
