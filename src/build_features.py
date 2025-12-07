from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from .utils import DATA_DIR, ensure_directories


def build_node_features(df_raw: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate per-timestamp counters into per-node features.

    Result: one row per IP with features like
      - mean / std / max of bytes_in, bytes_out, packets_in, packets_out
      - ratios (bytes_out/bytes_in, packets_out/packets_in)
      - spike factor (max / mean for bytes_out)
      - number of observations
      - is_suspicious (from simulation; not used for training)
    """
    if df_raw.empty:
        raise ValueError("Input raw traffic dataframe is empty.")

    group = df_raw.groupby("ip", as_index=True)

    agg = group.agg(
        bytes_in_mean=("bytes_in", "mean"),
        bytes_in_std=("bytes_in", "std"),
        bytes_in_max=("bytes_in", "max"),
        bytes_out_mean=("bytes_out", "mean"),
        bytes_out_std=("bytes_out", "std"),
        bytes_out_max=("bytes_out", "max"),
        packets_in_mean=("packets_in", "mean"),
        packets_in_std=("packets_in", "std"),
        packets_out_mean=("packets_out", "mean"),
        packets_out_std=("packets_out", "std"),
        n_observations=("timestamp", "count"),
        # True labels from simulation (for evaluation only)
        is_suspicious=("is_suspicious", "max"),
    )

    # Derived ratios and spike metrics
    eps = 1e-6
    agg["bytes_out_in_ratio"] = agg["bytes_out_mean"] / (
        agg["bytes_in_mean"] + eps
    )
    agg["packets_out_in_ratio"] = agg["packets_out_mean"] / (
        agg["packets_in_mean"] + eps
    )
    agg["bytes_out_spike_factor"] = agg["bytes_out_max"] / (
        agg["bytes_out_mean"] + eps
    )

    # Replace any NaNs (e.g., std with single sample) with zeros
    agg = agg.replace([np.inf, -np.inf], np.nan).fillna(0.0)

    # Move IP from index to column
    agg = agg.reset_index()

    return agg


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build per-node features from raw traffic counters."
    )
    parser.parse_args()  # currently no CLI args, but keeps structure consistent

    ensure_directories()

    raw_path = DATA_DIR / "raw_traffic.csv"
    if not raw_path.exists():
        raise FileNotFoundError(
            f"Could not find {raw_path}. "
            "Run `python -m src.simulate_data` first."
        )

    df_raw = pd.read_csv(raw_path, parse_dates=["timestamp"])
    df_features = build_node_features(df_raw)

    output_path = DATA_DIR / "node_features.csv"
    df_features.to_csv(output_path, index=False)

    print(f"Node-level features written to: {output_path}")
    print(df_features.head())


if __name__ == "__main__":
    main()
