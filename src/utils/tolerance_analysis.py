"""
Tolerance-based analysis for compressed RDKit descriptor representations.

This script reads the long-format summary metrics table produced by:

    python -m src.utils.collect_summary_metrics

and computes:

1. outputs/metrics/tolerance_analysis.csv
   Full table with baseline-relative metrics, including:
   - RMSE increase percentage
   - MAE increase percentage
   - R² retained percentage
   - tolerance flags

2. outputs/metrics/minimal_acceptable_representations.csv
   Minimal acceptable compressed representations under a user-defined tolerance.

Default tolerance rule:
    A compressed representation is acceptable if:

        RMSE_compressed <= RMSE_original * (1 + 0.10)
        AND
        R2_compressed >= R2_original * 0.90

Run from project root:

    python -m src.utils.tolerance_analysis

Examples:

    python -m src.utils.tolerance_analysis \
        --rmse-tolerance 0.10 \
        --r2-retention 0.90

    python -m src.utils.tolerance_analysis \
        --rule any \
        --rmse-tolerance 0.05 \
        --r2-retention 0.95
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable, List

import numpy as np
import pandas as pd

try:
    from src.config.paths import METRICS_DIR
except ImportError:
    METRICS_DIR = Path("outputs/metrics")


DEFAULT_INPUT = METRICS_DIR / "summary_metrics_long.csv"
DEFAULT_TOLERANCE_OUTPUT = METRICS_DIR / "tolerance_analysis.csv"
DEFAULT_MINIMAL_OUTPUT = METRICS_DIR / "minimal_acceptable_representations.csv"


CORE_COLUMNS: List[str] = [
    "category",
    "target_column",
    "method",
    "config_method",
    "ae_type",
    "summary_key",
    "n_components",
    "rmse_mean",
    "rmse_std",
    "mae_mean",
    "mae_std",
    "r2_mean",
    "r2_std",
    "orig_rmse_mean",
    "orig_mae_mean",
    "orig_r2_mean",
    "rmse_delta",
    "rmse_increase_pct",
    "mae_delta",
    "mae_increase_pct",
    "r2_delta",
    "r2_retained_pct",
    "rmse_ok",
    "r2_ok",
    "acceptable_strict",
    "acceptable_any",
    "acceptable_selected_rule",
]


MINIMAL_COLUMNS: List[str] = [
    "minimal_scope",
    "selection_rule",
    "category",
    "target_column",
    "method",
    "config_method",
    "ae_type",
    "summary_key",
    "n_components",
    "rmse_mean",
    "rmse_increase_pct",
    "mae_mean",
    "mae_increase_pct",
    "r2_mean",
    "r2_retained_pct",
    "orig_rmse_mean",
    "orig_mae_mean",
    "orig_r2_mean",
    "fit_time_mean",
    "predict_time_mean",
    "total_time_mean",
]


def infer_category(endpoint: str) -> str:
    """Infer ADMET category from endpoint name prefix."""
    if not isinstance(endpoint, str) or "_" not in endpoint:
        return "Unknown"
    return endpoint.split("_", 1)[0]


def read_summary_metrics(input_path: Path) -> pd.DataFrame:
    """Read the long-format summary metrics CSV."""
    if not input_path.exists():
        raise FileNotFoundError(
            f"Input file not found: {input_path}. "
            "Run `python -m src.utils.collect_summary_metrics` first."
        )

    df = pd.read_csv(input_path)

    required = {"target_column", "method", "rmse_mean", "mae_mean", "r2_mean"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Input file is missing required columns: {missing}")

    if "category" not in df.columns:
        df["category"] = df["target_column"].apply(infer_category)

    return df


def get_original_baselines(df: pd.DataFrame) -> pd.DataFrame:
    """Extract original baseline metrics per endpoint."""
    baseline_df = df[df["method"] == "original"].copy()

    if baseline_df.empty:
        raise ValueError("No original baseline rows found. Expected method == 'original'.")

    duplicated = baseline_df["target_column"].duplicated(keep=False)
    if duplicated.any():
        duplicated_targets = sorted(baseline_df.loc[duplicated, "target_column"].unique())
        raise ValueError(
            "Multiple original baseline rows found for target(s): "
            f"{duplicated_targets}. Keep one original run per endpoint."
        )

    baseline_df = baseline_df[
        ["target_column", "rmse_mean", "mae_mean", "r2_mean"]
    ].rename(
        columns={
            "rmse_mean": "orig_rmse_mean",
            "mae_mean": "orig_mae_mean",
            "r2_mean": "orig_r2_mean",
        }
    )

    return baseline_df


def compute_tolerance_analysis(
    df: pd.DataFrame,
    rmse_tolerance: float,
    r2_retention: float,
    rule: str,
) -> pd.DataFrame:
    """
    Compute baseline-relative metrics and tolerance flags.

    Parameters
    ----------
    df:
        Long-format summary metrics dataframe.
    rmse_tolerance:
        Maximum allowed relative RMSE increase, e.g. 0.10 for +10%.
    r2_retention:
        Minimum required retained R² fraction, e.g. 0.90 for 90%.
    rule:
        'strict' means RMSE and R² criteria must both pass.
        'any' means either RMSE or R² criterion may pass.
    """
    baseline_df = get_original_baselines(df)

    out = df.merge(baseline_df, on="target_column", how="left")

    if out[["orig_rmse_mean", "orig_mae_mean", "orig_r2_mean"]].isna().any().any():
        missing_targets = sorted(
            out.loc[out["orig_rmse_mean"].isna(), "target_column"].dropna().unique()
        )
        raise ValueError(f"Missing original baseline for target(s): {missing_targets}")

    out["rmse_delta"] = out["rmse_mean"] - out["orig_rmse_mean"]
    out["rmse_increase_pct"] = (out["rmse_mean"] / out["orig_rmse_mean"] - 1.0) * 100.0

    out["mae_delta"] = out["mae_mean"] - out["orig_mae_mean"]
    out["mae_increase_pct"] = (out["mae_mean"] / out["orig_mae_mean"] - 1.0) * 100.0

    out["r2_delta"] = out["r2_mean"] - out["orig_r2_mean"]
    out["r2_retained_pct"] = np.where(
        out["orig_r2_mean"] != 0,
        (out["r2_mean"] / out["orig_r2_mean"]) * 100.0,
        np.nan,
    )

    # Tolerance criteria.
    out["rmse_ok"] = out["rmse_mean"] <= out["orig_rmse_mean"] * (1.0 + rmse_tolerance)
    out["r2_ok"] = out["r2_mean"] >= out["orig_r2_mean"] * r2_retention

    out["acceptable_strict"] = out["rmse_ok"] & out["r2_ok"]
    out["acceptable_any"] = out["rmse_ok"] | out["r2_ok"]

    if rule == "strict":
        out["acceptable_selected_rule"] = out["acceptable_strict"]
    elif rule == "any":
        out["acceptable_selected_rule"] = out["acceptable_any"]
    else:
        raise ValueError("rule must be either 'strict' or 'any'")

    out["rmse_tolerance"] = float(rmse_tolerance)
    out["r2_retention"] = float(r2_retention)
    out["selection_rule"] = rule

    # Original baseline is not a compressed representation. Keep metrics, but do not
    # treat it as candidate for minimal acceptable compression.
    out.loc[out["method"] == "original", "acceptable_selected_rule"] = False

    return reorder_columns(out, CORE_COLUMNS)


def reorder_columns(df: pd.DataFrame, preferred_columns: Iterable[str]) -> pd.DataFrame:
    """Move preferred columns to the front while preserving all remaining columns."""
    preferred_existing = [col for col in preferred_columns if col in df.columns]
    remaining = [col for col in df.columns if col not in preferred_existing]
    return df[preferred_existing + remaining]


def select_minimal_per_method(tolerance_df: pd.DataFrame, rule: str) -> pd.DataFrame:
    """
    Select the minimal acceptable n_components per endpoint and method.

    Sorting priority:
    1. target_column
    2. method
    3. n_components ascending
    4. rmse_mean ascending
    5. r2_mean descending
    """
    candidates = tolerance_df[
        (tolerance_df["method"] != "original")
        & (tolerance_df["acceptable_selected_rule"])
    ].copy()

    if candidates.empty:
        return pd.DataFrame(columns=MINIMAL_COLUMNS)

    candidates["n_components_sort"] = candidates["n_components"].fillna(np.inf)

    selected = (
        candidates.sort_values(
            by=["target_column", "method", "n_components_sort", "rmse_mean", "r2_mean"],
            ascending=[True, True, True, True, False],
        )
        .groupby(["target_column", "method"], as_index=False)
        .head(1)
        .copy()
    )

    selected["minimal_scope"] = "per_endpoint_method"
    selected["selection_rule"] = rule
    selected = selected.drop(columns=["n_components_sort"], errors="ignore")

    return reorder_columns(selected, MINIMAL_COLUMNS)


def select_minimal_overall(tolerance_df: pd.DataFrame, rule: str) -> pd.DataFrame:
    """
    Select the single most compact acceptable representation per endpoint.

    Sorting priority:
    1. target_column
    2. n_components ascending
    3. rmse_mean ascending
    4. r2_mean descending
    5. total_time_mean ascending
    """
    candidates = tolerance_df[
        (tolerance_df["method"] != "original")
        & (tolerance_df["acceptable_selected_rule"])
    ].copy()

    if candidates.empty:
        return pd.DataFrame(columns=MINIMAL_COLUMNS)

    candidates["n_components_sort"] = candidates["n_components"].fillna(np.inf)
    candidates["total_time_sort"] = candidates.get("total_time_mean", np.nan)
    candidates["total_time_sort"] = candidates["total_time_sort"].fillna(np.inf)

    selected = (
        candidates.sort_values(
            by=[
                "target_column",
                "n_components_sort",
                "rmse_mean",
                "r2_mean",
                "total_time_sort",
            ],
            ascending=[True, True, True, False, True],
        )
        .groupby("target_column", as_index=False)
        .head(1)
        .copy()
    )

    selected["minimal_scope"] = "per_endpoint_overall"
    selected["selection_rule"] = rule
    selected = selected.drop(columns=["n_components_sort", "total_time_sort"], errors="ignore")

    return reorder_columns(selected, MINIMAL_COLUMNS)


def build_minimal_acceptable_table(tolerance_df: pd.DataFrame, rule: str) -> pd.DataFrame:
    """Build combined minimal acceptable representations table."""
    per_method = select_minimal_per_method(tolerance_df, rule=rule)
    overall = select_minimal_overall(tolerance_df, rule=rule)

    minimal_df = pd.concat([overall, per_method], ignore_index=True)

    if minimal_df.empty:
        return minimal_df

    minimal_df = minimal_df.sort_values(
        by=["target_column", "minimal_scope", "method", "n_components"],
        ascending=[True, True, True, True],
    ).reset_index(drop=True)

    return reorder_columns(minimal_df, MINIMAL_COLUMNS)


def print_report(
    tolerance_df: pd.DataFrame,
    minimal_df: pd.DataFrame,
    rmse_tolerance: float,
    r2_retention: float,
    rule: str,
) -> None:
    """Print concise CLI report."""
    print("\n=== Tolerance settings ===")
    print(f"RMSE tolerance: +{rmse_tolerance * 100:.1f}%")
    print(f"R² retention:   {r2_retention * 100:.1f}%")
    print(f"Rule:           {rule}")

    compressed = tolerance_df[tolerance_df["method"] != "original"]
    n_total = len(compressed)
    n_acceptable = int(compressed["acceptable_selected_rule"].sum())
    print("\n=== Candidate summary ===")
    print(f"Compressed candidates: {n_total}")
    print(f"Acceptable candidates: {n_acceptable}")

    if minimal_df.empty:
        print("\nNo acceptable compressed representations found under the selected rule.")
        return

    overall = minimal_df[minimal_df["minimal_scope"] == "per_endpoint_overall"].copy()

    display_cols = [
        "category",
        "target_column",
        "method",
        "ae_type",
        "n_components",
        "rmse_mean",
        "rmse_increase_pct",
        "r2_mean",
        "r2_retained_pct",
    ]
    display_cols = [col for col in display_cols if col in overall.columns]

    print("\n=== Minimal acceptable representation per endpoint ===")
    print(overall[display_cols].to_string(index=False))


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Compute tolerance analysis and minimal acceptable compressed representations."
    )

    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help="Input long-format summary metrics CSV. Default: outputs/metrics/summary_metrics_long.csv",
    )
    parser.add_argument(
        "--tolerance-output",
        type=Path,
        default=DEFAULT_TOLERANCE_OUTPUT,
        help="Output CSV for full tolerance analysis. Default: outputs/metrics/tolerance_analysis.csv",
    )
    parser.add_argument(
        "--minimal-output",
        type=Path,
        default=DEFAULT_MINIMAL_OUTPUT,
        help=(
            "Output CSV for minimal acceptable representations. "
            "Default: outputs/metrics/minimal_acceptable_representations.csv"
        ),
    )
    parser.add_argument(
        "--rmse-tolerance",
        type=float,
        default=0.10,
        help="Maximum allowed relative RMSE increase. Default: 0.10 means +10%%.",
    )
    parser.add_argument(
        "--r2-retention",
        type=float,
        default=0.90,
        help="Minimum required retained R² fraction. Default: 0.90 means 90%%.",
    )
    parser.add_argument(
        "--rule",
        choices=["strict", "any"],
        default="strict",
        help=(
            "Tolerance rule. 'strict' requires both RMSE and R² criteria. "
            "'any' requires at least one. Default: strict."
        ),
    )

    return parser.parse_args()


def main() -> None:
    """Main CLI entry point."""
    args = parse_args()

    if args.rmse_tolerance < 0:
        raise ValueError("--rmse-tolerance must be non-negative.")
    if not 0 <= args.r2_retention <= 1:
        raise ValueError("--r2-retention must be between 0 and 1.")

    df = read_summary_metrics(args.input)

    tolerance_df = compute_tolerance_analysis(
        df=df,
        rmse_tolerance=args.rmse_tolerance,
        r2_retention=args.r2_retention,
        rule=args.rule,
    )

    minimal_df = build_minimal_acceptable_table(tolerance_df, rule=args.rule)

    args.tolerance_output.parent.mkdir(parents=True, exist_ok=True)
    args.minimal_output.parent.mkdir(parents=True, exist_ok=True)

    tolerance_df.to_csv(args.tolerance_output, index=False)
    minimal_df.to_csv(args.minimal_output, index=False)

    print(f"\n✅ Saved tolerance analysis to: {args.tolerance_output}")
    print(f"✅ Saved minimal acceptable representations to: {args.minimal_output}")

    print_report(
        tolerance_df=tolerance_df,
        minimal_df=minimal_df,
        rmse_tolerance=args.rmse_tolerance,
        r2_retention=args.r2_retention,
        rule=args.rule,
    )


if __name__ == "__main__":
    main()

