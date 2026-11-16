"""GPU BPTT models and training for the formal CM-SNN/FC-SNN comparison."""

from .config import BPTTExperimentConfig, load_bptt_experiment_config
from .cuda_graphs import GraphedBPTTModel
from .lif_architectures import (
    DENSE,
    FORMAL_SPARSE_INIT,
    TOPOLOGY_LOCAL_SPARSE_INIT,
    TOPOLOGY_MATCHED,
    BPTTArchitectureSpec,
    LIFBPTTClassifier,
    build_bptt_architecture_spec,
    build_bptt_model,
)
from .poisson_input_cache import BPTTPoissonInputCache, load_bptt_poisson_input_cache
from .random_projection import (
    RandomProjectionLIFExpansion,
    build_random_projection_model,
    save_random_projection_matrix,
)
from .training import (
    bptt_fixed_hyperparameter_config,
    bptt_selected_hyperparameters,
    default_bptt_training_config,
    train_and_select_bptt_checkpoint,
)

__all__ = [
    "BPTTArchitectureSpec", "BPTTExperimentConfig", "BPTTPoissonInputCache", "DENSE",
    "FORMAL_SPARSE_INIT", "GraphedBPTTModel", "LIFBPTTClassifier", "RandomProjectionLIFExpansion",
    "TOPOLOGY_LOCAL_SPARSE_INIT", "TOPOLOGY_MATCHED",
    "bptt_fixed_hyperparameter_config", "bptt_selected_hyperparameters", "build_bptt_architecture_spec",
    "build_bptt_model", "default_bptt_training_config", "load_bptt_experiment_config",
    "load_bptt_poisson_input_cache", "save_random_projection_matrix", "build_random_projection_model",
    "train_and_select_bptt_checkpoint",
]
