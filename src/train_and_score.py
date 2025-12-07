from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler

from .utils import DATA_DIR, ensure_directories


def train_anomaly_model(df_features: pd.DataFrame) -> pd.DataFrame:
    """
    Train an unsupervised anomaly detector (IsolationForest) on node features,
    and produce anomaly scores + predicted labels per node.

    The model is trained *without* using the is_suspicious label.
    The label is only used afterwards to inspect how well the model did.
    """
    if df_features.empty:
        raise ValueError("Input features dataframe is empty.")

    # Keep IP and (optional) true label for later
    ip_col = df_features["ip"]
    true_labels = df_features.get("is_suspicious", pd.Series([None] * len(df_features)))

    # Select numeric feature columns only, excluding identifier/label
    feature_cols = [
        c
        for c in df_features.columns
        if c not in ("ip", "is_suspicious") and np.issubdtype(df_features[c].dtype, np.number)
    ]
    X = df_features[feature_cols].values

    # Standardize features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Fraction of nodes we *expect* to be anomalous (rough guess)
    contamination = 0.2  # 20%

    model = IsolationForest(
        n_estimators=200,
        contamination=contamination,
        random_state=42,
    )
    model.fit(X_scaled)

    # IsolationForest: lower scores = more anomalous.
    raw_scores = model.score_samples(X_scaled)
    anomaly_scores = -raw_scores  # flip so that higher = more anomalous

    # Derive a threshold from the distribution of scores
    threshold = np.quantile(anomaly_scores, 1.0 - contamination)
    predicted_is_suspicious = anomaly_scores >= threshold

    result = df_features.copy()
    result["anomaly_score"] = anomaly_scores
    result["predicted_is_suspicious"] = predicted_is_suspicious.astype(bool)

    # Add metadata columns for clarity
    result["model_contamination"] = contamination
    result["score_threshold"] = threshold

    # Attach for printing/evaluation
    result["ip"] = ip_col
    result["true_is_suspicious"] = true_labels

    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train anomaly detector on node features and score nodes."
    )
    parser.parse_args()  # no custom CLI args yet

    ensure_directories()

    feats_path = DATA_DIR / "node_features.csv"
    if not feats_path.exists():
        raise FileNotFoundError(
            f"Could not find {feats_path}. "
            "Run `python -m src.build_features` first."
        )

    df_features = pd.read_csv(feats_path)
    df_results = train_anomaly_model(df_features)

    # Save results
    output_path = DATA_DIR / "results.csv"
    df_results.to_csv(output_path, index=False)

    # Print a compact table sorted by anomaly_score
    display_cols = [
        "ip",
        "anomaly_score",
        "predicted_is_suspicious",
    ]
    if "true_is_suspicious" in df_results.columns:
        display_cols.append("true_is_suspicious")

    print("\nNode anomaly scores (sorted by most suspicious first):")
    print(
        df_results[display_cols]
        .sort_values("anomaly_score", ascending=False)
        .to_string(index=False)
    )

    # If we have true labels, print a quick evaluation summary
    if "true_is_suspicious" in df_results.columns:
        y_true = df_results["true_is_suspicious"].astype(bool).values
        y_pred = df_results["predicted_is_suspicious"].astype(bool).values

        print("\nConfusion matrix (rows = true, cols = predicted):")
        print(confusion_matrix(y_true, y_pred))

        print("\nClassification report:")
        print(classification_report(y_true, y_pred))

    print(f"\nFull results written to: {output_path}")


if __name__ == "__main__":
    main()
