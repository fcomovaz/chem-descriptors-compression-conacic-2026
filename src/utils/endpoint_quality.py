"""
Compute endpoint quality based on non-null ratio.

This script evaluates how complete each endpoint column is, based on the
percentage of non-missing values.

It supports two endpoint ranking scopes:
- global: rank all endpoints together by non-null ratio.
- local: rank endpoints within each ADMET category prefix, e.g. Absorption,
  Distribution, Metabolism, Excretion, Toxicity.
- all: print both global and local views.

Outputs:
- outputs/metrics/endpoint_quality.csv
- outputs/metrics/endpoint_quality_local_top.csv

Usage:
    python -m src.utils.endpoint_quality

Examples:
    python -m src.utils.endpoint_quality --top-scope global --top-k 10
    python -m src.utils.endpoint_quality --top-scope local --top-k 3
    python -m src.utils.endpoint_quality --top-scope all --top-k 5
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Literal

import pandas as pd

try:
    from src.config.paths import RAW_DATA_DIR, METRICS_DIR
except ImportError:
    RAW_DATA_DIR = Path("data/raw")
    METRICS_DIR = Path("outputs/metrics")


TopScope = Literal["global", "local", "all"]


def infer_endpoint_category(endpoint: str) -> str:
    """
    Infer ADMET category from endpoint name.

    Expected format examples:
    - Absorption_Solubility_AqSolDB -> Absorption
    - Distribution_PPBR_AZ -> Distribution
    - Metabolism_CYP2D6_Veith -> Metabolism
    - Excretion_Clearance_Microsome_AZ -> Excretion
    - Toxicity_LD50_Zhu -> Toxicity

    If no underscore is present, returns "Unknown".
    """
    if "_" not in endpoint:
        return "Unknown"
    return endpoint.split("_", 1)[0]


def compute_endpoint_quality(endpoints_path: Path) -> pd.DataFrame:
    """
    Compute endpoint completeness statistics.

    Parameters
    ----------
    endpoints_path:
        Path to molecules_endpoints.csv.

    Returns
    -------
    pd.DataFrame
        Endpoint quality table sorted globally by non_null_ratio descending.
    """
    df = pd.read_csv(endpoints_path)
    total_rows = len(df)

    results = []

    for col in df.columns:
        if col == "SMILES":
            continue

        non_null_count = int(df[col].notnull().sum())
        non_null_ratio = float(non_null_count / total_rows)
        missing_ratio = float(1.0 - non_null_ratio)
        category = infer_endpoint_category(col)

        results.append(
            {
                "category": category,
                "endpoint": col,
                "non_null_ratio": non_null_ratio,
                "non_null_count": non_null_count,
                "total_rows": int(total_rows),
                "missing_ratio": missing_ratio,
            }
        )

    df_quality = pd.DataFrame(results)

    df_quality = df_quality.sort_values(
        by=["non_null_ratio", "non_null_count", "endpoint"],
        ascending=[False, False, True],
    ).reset_index(drop=True)

    return df_quality


def compute_local_top(df_quality: pd.DataFrame, top_k: int) -> pd.DataFrame:
    """
    Compute top-k endpoints per category.

    Parameters
    ----------
    df_quality:
        Full endpoint quality dataframe.
    top_k:
        Number of endpoints to keep per category.

    Returns
    -------
    pd.DataFrame
        Local top-k endpoint table by category.
    """
    if df_quality.empty:
        return df_quality.copy()

    df_sorted = df_quality.sort_values(
        by=["category", "non_null_ratio", "non_null_count", "endpoint"],
        ascending=[True, False, False, True],
    )

    return (
        df_sorted.groupby("category", group_keys=False)
        .head(top_k)
        .reset_index(drop=True)
    )


def normalize_top_scope(raw_scope: str) -> TopScope:
    """
    Normalize top-scope argument and support common typo aliases.
    """
    scope = raw_scope.strip().lower()

    aliases = {
        "globlal": "global",
        "global": "global",
        "local": "local",
        "both": "all",
        "all": "all",
    }

    if scope not in aliases:
        valid = ", ".join(sorted(set(aliases.values())))
        raise ValueError(f"Invalid --top-scope '{raw_scope}'. Valid values: {valid}")

    return aliases[scope]  # type: ignore[return-value]


def print_global_top(df_quality: pd.DataFrame, top_k: int) -> None:
    """Print top-k endpoints globally."""
    print("\n=== TOP GLOBAL ENDPOINTS ===")
    print(df_quality.head(top_k).to_string(index=False))


def print_local_top(df_local_top: pd.DataFrame) -> None:
    """Print top-k endpoints per category."""
    print("\n=== TOP LOCAL ENDPOINTS BY CATEGORY ===")

    if df_local_top.empty:
        print("No endpoint rows available.")
        return

    for category in df_local_top["category"].unique():
        print(f"\n--- {category} ---")
        category_df = df_local_top[df_local_top["category"] == category]
        print(category_df.to_string(index=False))


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Compute endpoint quality based on non-null ratio."
    )

    parser.add_argument(
        "--endpoints",
        type=Path,
        default=RAW_DATA_DIR / "molecules_endpoints.csv",
        help="Path to endpoints CSV.",
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of top endpoints to display. For local scope, top-k per category.",
    )

    parser.add_argument(
        "--top-scope",
        type=str,
        default="global",
        choices=["global", "globlal", "local", "all", "both"],
        help=(
            "Ranking scope to print: 'global' ranks all endpoints together, "
            "'local' ranks endpoints within each category, 'all' prints both. "
            "The typo alias 'globlal' is accepted as 'global'."
        ),
    )

    return parser.parse_args()


def main() -> None:
    """Main entry point."""
    args = parse_args()
    top_scope = normalize_top_scope(args.top_scope)

    if args.top_k <= 0:
        raise ValueError("--top-k must be a positive integer.")

    df_quality = compute_endpoint_quality(args.endpoints)
    df_local_top = compute_local_top(df_quality, top_k=args.top_k)

    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    global_output_path = METRICS_DIR / "endpoint_quality.csv"
    local_output_path = METRICS_DIR / "endpoint_quality_local_top.csv"

    df_quality.to_csv(global_output_path, index=False)
    df_local_top.to_csv(local_output_path, index=False)

    print(f"\n✅ Saved global ranking to: {global_output_path}")
    print(f"✅ Saved local top-k ranking to: {local_output_path}")

    if top_scope in {"global", "all"}:
        print_global_top(df_quality, args.top_k)

    if top_scope in {"local", "all"}:
        print_local_top(df_local_top)


if __name__ == "__main__":
    main()

