from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import pandas as pd

from .utils import DATA_DIR, REPORTS_DIR, ensure_directories


def plot_anomaly_scores(df_results: pd.DataFrame, output_path) -> None:
    """
    Create a simple bar plot of anomaly scores per IP.
    """
    df_sorted = df_results.sort_values("anomaly_score", ascending=False)

    ips = df_sorted["ip"].astype(str).tolist()
    scores = df_sorted["anomaly_score"].values

    plt.figure(figsize=(10, 5))
    plt.bar(range(len(ips)), scores)
    plt.xticks(range(len(ips)), ips, rotation=45, ha="right")
    plt.ylabel("Anomaly score (higher = more suspicious)")
    plt.xlabel("IP address")
    plt.title("Node anomaly scores")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Visualize anomaly scores per node."
    )
    parser.parse_args()  # no custom CLI args yet

    ensure_directories()

    results_path = DATA_DIR / "results.csv"
    if not results_path.exists():
        raise FileNotFoundError(
            f"Could not find {results_path}. "
            "Run `python -m src.train_and_score` first."
        )

    df_results = pd.read_csv(results_path)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    plot_path = REPORTS_DIR / "anomaly_scores_by_ip.png"
    plot_anomaly_scores(df_results, plot_path)

    print(f"Anomaly score plot written to: {plot_path}")


if __name__ == "__main__":
    main()
