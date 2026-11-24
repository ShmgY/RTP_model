"""Random-control frontends and the Spi-Fly associative readout."""

from .config import load_random_control_config
from .drosophila_dataset import DrosophilaOlfactoryDataset, load_drosophila_olfactory_dataset
from .random_projection import (
    RandomProjectionLIFExpansion,
    build_random_projection_model,
    export_random_projection_counts,
    export_random_projection_raster_events,
    save_random_projection_matrix,
)
from .associative_learning import (
    AssociativeFeatureSet,
    AssociativeLearningReadout,
    build_associative_readout,
    fit_select_associative_readout,
    load_associative_features,
)
from .spifly_associative import (
    SpiFlyAssociativeSNN,
    build_spifly_associative_model,
    encode_drosophila_analog_traces,
    load_spifly_associative_config,
)

__all__ = [
    "RandomProjectionLIFExpansion",
    "AssociativeFeatureSet",
    "AssociativeLearningReadout",
    "DrosophilaOlfactoryDataset",
    "SpiFlyAssociativeSNN",
    "build_random_projection_model",
    "build_associative_readout",
    "fit_select_associative_readout",
    "build_spifly_associative_model",
    "export_random_projection_counts",
    "export_random_projection_raster_events",
    "encode_drosophila_analog_traces",
    "load_associative_features",
    "load_drosophila_olfactory_dataset",
    "load_random_control_config",
    "load_spifly_associative_config",
    "save_random_projection_matrix",
]
