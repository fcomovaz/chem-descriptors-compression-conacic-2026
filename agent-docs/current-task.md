# Current Task

## Status

`autoencoder_run.py` implemented.

## Goal

`src/dimensionality_reduction/autoencoder_run.py` has been implemented using `pca_run.py` and `umap_run.py` as the reference templates.

## Details

- **Supported default AE types**: `mlp`, `denoising`, `sparse`.
- **Additional selectable AE types**: `regularized`, `residual`.
- **AE Aliases**: `contractive_like` is an alias for `regularized` and is not an exact contractive autoencoder.
- **Dynamic Monotonic Architecture**: Autoencoder hidden dimensions dynamically sized based on `latent_dim` filtered from `[128, 64, 32, 16]`.

## Next Step

The next recommended task is `tests/smoke/test_autoencoder_run.sh` to verify correctness.
