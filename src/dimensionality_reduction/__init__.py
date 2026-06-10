"""
Dimensionality reduction package containing baseline and compression methods.
"""

from src.dimensionality_reduction.base import (
	build_dr_metadata,
	build_representation_name,
	embedding_to_dataframe,
	get_compression_percentage,
	get_compression_ratio,
	validate_embedding_shape,
	validate_n_components,
)
from src.dimensionality_reduction.pca_run import run_pca_experiment
from src.dimensionality_reduction.umap_run import run_umap_experiment
from src.dimensionality_reduction.autoencoder_run import run_autoencoder_experiment
from src.dimensionality_reduction.svd_run import run_svd_experiment


__all__ = [
	"validate_n_components",
	"get_compression_ratio",
	"get_compression_percentage",
	"build_representation_name",
	"embedding_to_dataframe",
	"validate_embedding_shape",
	"build_dr_metadata",
	"run_pca_experiment",
	"run_umap_experiment",
	"run_autoencoder_experiment",
	"run_svd_experiment",
]

