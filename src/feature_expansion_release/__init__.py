"""Feature expansion frontends and the Spi-Fly associative readout."""

from .config import load_feature_expansion_config
from .drosophila_dataset import DrosophilaOlfactoryDataset, load_drosophila_olfactory_dataset
from .random_projection import (
    RandomProjectionLIFExpansion,
    build_random_projection_model,
    export_random_projection_counts,
    save_random_projection_matrix,
)
from .spifly_associative import (
    SpiFlyAssociativeSNN,
    build_spifly_associative_model,
    load_spifly_associative_config,
)

__all__ = [
    "RandomProjectionLIFExpansion",
    "DrosophilaOlfactoryDataset",
    "SpiFlyAssociativeSNN",
    "build_random_projection_model",
    "build_spifly_associative_model",
    "export_random_projection_counts",
    "load_drosophila_olfactory_dataset",
    "load_feature_expansion_config",
    "load_spifly_associative_config",
    "save_random_projection_matrix",
]
