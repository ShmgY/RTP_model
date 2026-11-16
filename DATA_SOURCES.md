# Data sources and attribution

The files under `dataset/` are included as inputs for reproducibility. The
dataset-specific license applies to those source files; it does not license
the repository's software or automatically cover the derived split tables.

| Release ID | Included files | Source and citation | License / status |
| --- | --- | --- | --- |
| `uci_gas_drift` | UCI archive in `dataset/uci_gas_drift/original/` | Alexander Vergara, [Gas Sensor Array Drift Dataset](https://doi.org/10.24432/C5RP6W), UCI Machine Learning Repository, 2012. | UCI lists CC BY 4.0 on the current dataset page. An older UCI page also says research use only; check the page terms before commercial redistribution. |
| `uci_drift_concentration` | UCI archive in `dataset/uci_drift_concentration/original/` | Alexander Vergara, [Gas Sensor Array Drift at Different Concentrations](https://doi.org/10.24432/C5MK6M), UCI Machine Learning Repository, 2013. | UCI lists CC BY 4.0. Cite the dataset DOI when reusing it. |
| `hc_odor_dataset` | The DoOR receptor/odorant tables in `dataset/hc_odor_dataset/original/` | Based on DoOR 2.0.1, [DoOR.data](https://github.com/ropensci/DoOR.data) and [DoOR 2.0](https://doi.org/10.1038/srep21841). The project selects 20 odorants, three receptor channels, and spontaneous firing rates for the HC experiment. | DoOR.data declares CC BY-SA 4.0. The precise upstream provenance and license of each bundled CSV/TXT file should be confirmed against the source checkout before redistribution. |
| `drosophila_melanogaster_olfactory` | Generated voltage traces, generation config, and fixed split | Synthetic traces converted from the project's Spi-Fly generated dataset. The source pickle SHA256 and generation parameters are recorded in `dataset/drosophila_melanogaster_olfactory/original/generation_config.json`. | Project-generated derivative; source project URL and permission/license have not yet been recorded. Confirm before redistribution. |

The formal split tables and preprocessed rates are derived project artifacts.
Their derivation is described in the dataset READMEs and runtime configs. They
should be redistributed only with the corresponding source-data attribution and
license terms.

## Software license and citation

No software license has been selected for this repository yet. Until the
maintainers choose and add one, the repository code is not granted an open
source license. The code license must be decided separately from the upstream
dataset terms. Add the maintainers' preferred software license and author list
before calling this a fully licensed public release.
