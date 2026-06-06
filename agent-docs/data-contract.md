# Data Contract

## Input Files

### molecules_descriptors.csv
- Contains:
  - SMILES column
  - 217 RDKit descriptors

### molecules_endpoints.csv
- Contains:
  - SMILES or molecule ID
  - Multiple endpoint columns

## Output Data

### Processed descriptors
- Zero-variance removed (~214 features)
- signed_log1p applied
- standardized

## Rules

- No preprocessing using full dataset before split
- Feature selection must be fitted on train only
- Same transformation applied to test

