# Review Checklist

## General

- Code uses English.
- No hardcoded absolute paths.
- Imports are clean.
- Functions are modular.
- Scripts can run independently.

## Leakage Safety

- Splitting happens before preprocessing.
- Zero-variance filtering is fitted on train only.
- Scaling is fitted on train only.
- Dimensionality reduction is fitted on train only.
- Test data is only transformed, never fitted.

## Outputs

- Outputs go under outputs/runs/<run_id>/.
- No overwriting of previous runs.
- Config is saved.
- Metrics are saved.
- Logs are saved.
- Timing is saved.

## Reproducibility

- Random seed is used.
- Random seed is logged.
- CV settings are logged.
- Method parameters are logged.

## Agent Safety

- Only allowed files are modified.
- Existing contracts are respected.
- Ambiguities are documented in known-issues.md.

