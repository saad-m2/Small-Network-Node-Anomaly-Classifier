from __future__ import annotations

import argparse
from datetime import datetime
from typing import List

import numpy as np
import pandas as pd

from .utils import DATA_DIR, ensure_directories, set_random_seed


def generate_ip_addresses(n_nodes: int, base: str = "10.0.0.") -> List[str]:
    """
    Generate a list of IPv4 addresses like 10.0.0.1, 10.0.0.2, ...
    """
    return [f"{base}{i + 1}" for i in range(n_nodes)]


def simulate_traffic(
    n_nodes: int = 15,
    n_suspicious: int | None = None,
    n_minutes: int = 120,
    interval_minutes: int = 1,
) -> pd.DataFrame:
    """
    Simulate per-minute traffic counters for a small set of nodes.

    For each IP and timestamp we generate:
      - bytes_in, bytes_out
      - packets_in, packets_out
      - is_suspicious (bool flag used only for evaluation later)

    Suspicious nodes are configured to have:
      - higher bytes_out on average
      - more frequent / larger spikes in bytes_out
    """
    if n_suspicious is None:
        # ~20% of nodes are suspicious by default
        n_suspicious = max(1, int(0.2 * n_nodes))

    ip_addresses = generate_ip_addresses(n_nodes)
    set_random_seed(42)

    # Choose which IPs are suspicious
    suspicious_ips = set(
        np.random.choice(ip_addresses, size=n_suspicious, replace=False)
    )

    # Time index
    start_time = pd.Timestamp(datetime.now()).floor("min")
    timestamps = pd.date_range(
        start=start_time,
        periods=n_minutes,
        freq=f"{interval_minutes}min",
    )

    records = []

    for ip in ip_addresses:
        is_suspicious_node = ip in suspicious_ips

        # Base intensity parameters differ slightly for each node
        base_bytes_in = np.random.uniform(4_000, 8_000)
        base_bytes_out = base_bytes_in * np.random.uniform(0.6, 0.9)

        if is_suspicious_node:
            # Suspicious nodes send more data out
            base_bytes_out *= np.random.uniform(2.0, 3.0)

        base_packets_in = base_bytes_in / np.random.uniform(500, 900)
        base_packets_out = base_bytes_out / np.random.uniform(500, 900)

        for ts in timestamps:
            # Draw counts from Poisson around the base
            bytes_in = np.random.poisson(lam=base_bytes_in)
            bytes_out = np.random.poisson(lam=base_bytes_out)
            packets_in = np.random.poisson(lam=base_packets_in)
            packets_out = np.random.poisson(lam=base_packets_out)

            # Occasionally inject spikes, more aggressive for suspicious nodes
            if is_suspicious_node:
                if np.random.rand() < 0.10:  # 10% of the time
                    spike_factor = np.random.uniform(2.0, 5.0)
                    bytes_out = int(bytes_out * spike_factor)
                    packets_out = int(packets_out * spike_factor)
            else:
                if np.random.rand() < 0.03:  # 3% of the time
                    spike_factor = np.random.uniform(1.5, 3.0)
                    bytes_out = int(bytes_out * spike_factor)
                    packets_out = int(packets_out * spike_factor)

            records.append(
                {
                    "timestamp": ts,
                    "ip": ip,
                    "bytes_in": int(bytes_in),
                    "bytes_out": int(bytes_out),
                    "packets_in": int(packets_in),
                    "packets_out": int(packets_out),
                    "is_suspicious": bool(is_suspicious_node),
                }
            )

    df = pd.DataFrame.from_records(records)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Simulate synthetic network traffic counters per IP."
    )
    parser.add_argument("--nodes", type=int, default=15, help="Number of nodes (IPs).")
    parser.add_argument(
        "--minutes",
        type=int,
        default=120,
        help="Number of minutes to simulate (per 1-minute interval).",
    )
    args = parser.parse_args()

    ensure_directories()

    df = simulate_traffic(n_nodes=args.nodes, n_minutes=args.minutes)
    output_path = DATA_DIR / "raw_traffic.csv"
    df.to_csv(output_path, index=False)

    print(f"Simulated traffic data written to: {output_path}")
    print(df.head())


if __name__ == "__main__":
    main()
