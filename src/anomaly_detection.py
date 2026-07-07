import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from .utils import get_default_data_path


def load_dataset(csv_path: str | None = None) -> pd.DataFrame:
    """
    Load the smart meter dataset from CSV.

    Parameters
    ----------
    csv_path : str | None
        Path to the CSV file. If None, the default path is used.

    Returns
    -------
    pd.DataFrame
        Loaded dataset.
    """
    if csv_path is None:
        csv_path = get_default_data_path()

    df = pd.read_csv(csv_path)
    return df


def run_isolation_forest(df: pd.DataFrame, contamination: float = 0.08) -> pd.DataFrame:
    """
    Run Isolation Forest on selected features to detect anomalous consumption patterns.

    Parameters
    ----------
    df : pd.DataFrame
        Input dataset.
    contamination : float
        Proportion of anomalies the algorithm should expect in the data.

    Returns
    -------
    pd.DataFrame
        Dataset with an additional 'anomaly_flag' column (1 for normal, -1 for anomaly).
    """
    # Use a richer feature set including temporal, customer, and area-risk information
    feature_columns = [
        "daily_consumption",
        "night_consumption",
        "monthly_average",
        "is_weekend",
        "customer_type_code",
        "area_athi",
    ]

    X = df[feature_columns].values

    # Scale features for better behaviour of distance-based models
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = IsolationForest(
        n_estimators=300,
        contamination=contamination,
        random_state=42,
    )

    df["anomaly_flag"] = model.fit_predict(X_scaled)
    # Higher anomaly_score means more anomalous
    df["anomaly_score"] = -model.decision_function(X_scaled)
    return df


def print_suspicious_meters(df: pd.DataFrame) -> None:
    """
    Print basic information about suspicious meters detected as anomalies.

    Parameters
    ----------
    df : pd.DataFrame
        Dataset with 'anomaly_flag' column.
    """
    anomalies = df[df["anomaly_flag"] == -1].copy()

    if anomalies.empty:
        print("No anomalies detected by the model.")
        return

    print("Suspicious meter readings (anomalies):")
    print(
        anomalies[
            [
                "meter_id",
                "day",
                "area",
                "transformer_id",
                "customer_type",
                "daily_consumption",
                "night_consumption",
                "monthly_average",
                "area_athi",
                "is_weekend",
                "anomaly_score",
            ]
        ].sort_values("anomaly_score", ascending=False).head(20)
    )

    meter_stats = (
        anomalies.groupby(["meter_id", "customer_type"])
        .agg(
            anomalous_readings=("anomaly_flag", "size"),
            avg_anomaly_score=("anomaly_score", "mean"),
        )
        .sort_values(by=["anomalous_readings", "avg_anomaly_score"], ascending=False)
        .reset_index()
    )

    print("\nMeters ranked by number and severity of anomalous readings:")
    print(meter_stats.head(20))

    # Area-level view: how anomalies relate to ATHI
    area_stats = (
        anomalies.groupby("area")
        .agg(
            area_athi_mean=("area_athi", "mean"),
            anomalous_readings=("anomaly_flag", "size"),
            avg_anomaly_score=("anomaly_score", "mean"),
        )
        .sort_values(by=["area_athi_mean", "avg_anomaly_score"], ascending=False)
        .reset_index()
    )

    print("\nArea-level anomaly summary (using ATHI as context):")
    print(area_stats)

    # Persist detailed results for offline analysis
    anomalies.to_csv("data/suspicious_readings.csv", index=False)
    meter_stats.to_csv("data/suspicious_meters.csv", index=False)
    area_stats.to_csv("data/area_risk_summary.csv", index=False)


if __name__ == "__main__":
    data = load_dataset()
    data_with_flags = run_isolation_forest(data)
    print_suspicious_meters(data_with_flags)

