import os
import numpy as np
import pandas as pd


def _even_categorical_assignment(
    n: int, labels: list[str], rng: np.random.Generator
) -> np.ndarray:
    """
    Assign categorical labels so each label count differs by at most one, then shuffle.
    """
    k = len(labels)
    base, remainder = divmod(n, k)
    assigned: list[str] = []
    for i, label in enumerate(labels):
        count = base + (1 if i < remainder else 0)
        assigned.extend([label] * count)
    arr = np.array(assigned, dtype=object)
    rng.shuffle(arr)
    return arr


def _skewed_customer_type_assignment(
    n: int,
    rng: np.random.Generator,
    frac_industrial: float = 0.05,
    frac_commercial: float = 0.23,
) -> np.ndarray:
    """
    Assign customer counts so residential > commercial > industrial (strict order).

    At n=1000 this is approximately 720 / 230 / 50 (remainder goes to residential).
    """
    n_ind = max(1, int(round(n * frac_industrial)))
    n_com = max(n_ind + 1, int(round(n * frac_commercial)))
    n_res = n - n_ind - n_com

    while n_res <= n_com and n_com > n_ind:
        n_com -= 1
        n_res = n - n_ind - n_com

    assigned = ["residential"] * n_res + ["commercial"] * n_com + ["industrial"] * n_ind
    arr = np.array(assigned, dtype=object)
    rng.shuffle(arr)
    return arr


def generate_smart_meter_data(
    n_meters: int = 1000,
    n_days: int = 30,
    random_state: int = 42,
    output_path: str = os.path.join("data", "smart_meter_data.csv"),
) -> pd.DataFrame:
    """
    Generate synthetic smart meter consumption data with injected anomalous patterns.

    Parameters
    ----------
    n_meters : int
        Number of unique smart meters.
    n_days : int
        Number of days of consumption per meter.
    random_state : int
        Seed for reproducibility.
    output_path : str
        Path where the generated CSV will be saved.

    Returns
    -------
    pd.DataFrame
        Generated dataset including some injected anomalies.
    """
    rng = np.random.default_rng(random_state)

    # Ensure output directory exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    meter_ids = np.arange(1, n_meters + 1)

    # Assign each meter to an area, transformer, and customer type
    areas = [f"Area_{i}" for i in range(1, 4)]
    transformers = [f"TX_{i}" for i in range(1, 26)]  # 25 feeders

    meter_area_labels = _even_categorical_assignment(n_meters, areas, rng)
    meter_tx_labels = _even_categorical_assignment(n_meters, transformers, rng)
    meter_customer_type_labels = _skewed_customer_type_assignment(n_meters, rng)

    records = []
    for meter_idx, meter_id in enumerate(meter_ids):
        area = meter_area_labels[meter_idx]
        transformer_id = meter_tx_labels[meter_idx]
        customer_type = meter_customer_type_labels[meter_idx]

        # Base normal consumption for this meter depends on customer type
        if customer_type == "residential":
            base_daily_mean = rng.uniform(16.0, 24.0)
            base_night_mean = rng.uniform(4.0, 8.0)
        elif customer_type == "commercial":
            base_daily_mean = rng.uniform(22.0, 32.0)
            base_night_mean = rng.uniform(3.0, 7.0)
        else:  # industrial
            base_daily_mean = rng.uniform(30.0, 50.0)
            base_night_mean = rng.uniform(2.0, 6.0)

        # Daily values over n_days (normal behaviour before anomalies)
        daily_consumption = rng.normal(loc=base_daily_mean, scale=3.0, size=n_days)
        night_consumption = rng.normal(loc=base_night_mean, scale=1.8, size=n_days)

        # Add simple weekly pattern: weekends behave differently by customer type
        days_index = np.arange(n_days)
        is_weekend = np.isin(days_index % 7, [5, 6])
        if customer_type == "residential":
            # Slightly higher usage on weekends at home
            daily_consumption[is_weekend] *= rng.uniform(1.05, 1.25)
            night_consumption[is_weekend] *= rng.uniform(1.05, 1.20)
        elif customer_type == "commercial":
            # Lower usage on weekends for offices/shops
            daily_consumption[is_weekend] *= rng.uniform(0.60, 0.85)
        else:  # industrial - more stable but slightly lower on weekends
            daily_consumption[is_weekend] *= rng.uniform(0.80, 0.95)

        # Clip to reasonable physical ranges with extended upper bounds
        daily_consumption = np.clip(daily_consumption, 5.0, 75.0)
        night_consumption = np.clip(night_consumption, 1.0, 40.0)

        for day in range(1, n_days + 1):
            day_index = day - 1
            day_of_week = day_index % 7  # 0=Mon ... 6=Sun
            weekend_flag = 1 if day_of_week in (5, 6) else 0
            records.append(
                {
                    "meter_id": meter_id,
                    "day": day,
                    "area": area,
                    "transformer_id": transformer_id,
                    "customer_type": customer_type,
                    "day_of_week": day_of_week,
                    "is_weekend": weekend_flag,
                    "daily_consumption": float(daily_consumption[day_index]),
                    "night_consumption": float(night_consumption[day_index]),
                }
            )

    df = pd.DataFrame(records)

    # Compute monthly average per meter and broadcast to all its days
    monthly_avg = (
        df.groupby("meter_id")["daily_consumption"].mean().rename("monthly_average")
    )
    df = df.merge(monthly_avg, on="meter_id")

    # ------------------------------------------------------------------
    # Area-level historical theft context (Area Theft History Index - ATHI)
    # ------------------------------------------------------------------
    # We simulate historical theft-related information per area such as:
    # - recent theft incidents
    # - older theft incidents
    # - repeat offenses
    # - inspections that found issues
    # and combine them into a time-weighted risk index.
    history_records = []
    for area in areas:
        recent_incidents = rng.integers(0, 15)  # last 12 months
        older_incidents = rng.integers(0, 20)  # 1–3 years ago
        repeat_offenses = rng.integers(0, max(1, recent_incidents // 2) + 1)
        inspections_with_issues = rng.integers(0, 10)

        # Time-weighted: recent incidents and repeat offenses matter more
        raw_index = (
            1.2 * recent_incidents
            + 0.5 * older_incidents
            + 1.8 * repeat_offenses
            + 1.0 * inspections_with_issues
        )

        history_records.append(
            {
                "area": area,
                "recent_incidents": int(recent_incidents),
                "older_incidents": int(older_incidents),
                "repeat_offenses": int(repeat_offenses),
                "inspections_with_issues": int(inspections_with_issues),
                "raw_history_score": float(raw_index),
            }
        )

    area_history = pd.DataFrame(history_records)
    max_raw = area_history["raw_history_score"].max()
    if max_raw > 0:
        area_history["area_athi_base"] = area_history["raw_history_score"] / max_raw
    else:
        area_history["area_athi_base"] = 0.0

    # Attach the base ATHI to each reading via area
    df = df.merge(area_history[["area", "area_athi_base"]], on="area")

    # Slight daily evolution of ATHI to reflect time weighting within the month
    # (later days are influenced slightly more by recent incidents)
    day_factor = 0.9 + 0.2 * (df["day"] / n_days)
    noise = rng.normal(loc=1.0, scale=0.03, size=len(df))
    df["area_athi"] = (df["area_athi_base"] * day_factor * noise).clip(0.0, 1.0)

    # Inject synthetic theft-like anomalies for ~5–10% of meters
    n_anomalous_meters = rng.integers(
        int(0.05 * n_meters), int(0.10 * n_meters) + 1
    )
    anomalous_meters = rng.choice(meter_ids, size=n_anomalous_meters, replace=False)

    for meter_id in anomalous_meters:
        anomaly_type = rng.choice(
            ["sudden_drop", "high_night_usage", "irregular_spikes"]
        )
        meter_mask = df["meter_id"] == meter_id
        meter_indices = df.index[meter_mask]

        if anomaly_type == "sudden_drop":
            # Simulate meter bypass: sharp drop in daily consumption for last third of the month
            affected_idx = meter_indices[int(len(meter_indices) * 2 / 3) :]
            df.loc[affected_idx, "daily_consumption"] *= rng.uniform(0.1, 0.3)

        elif anomaly_type == "high_night_usage":
            # Simulate unusually high night consumption on random days
            affected_days = rng.choice(
                meter_indices, size=max(3, len(meter_indices) // 4), replace=False
            )
            df.loc[affected_days, "night_consumption"] *= rng.uniform(2.5, 4.0)

        elif anomaly_type == "irregular_spikes":
            # Simulate irregular spikes in daily consumption
            affected_days = rng.choice(
                meter_indices, size=max(3, len(meter_indices) // 5), replace=False
            )
            df.loc[affected_days, "daily_consumption"] *= rng.uniform(1.8, 3.0)

    # Recompute monthly_average after anomalies
    monthly_avg_after = (
        df.groupby("meter_id")["daily_consumption"].mean().rename("monthly_average")
    )
    df = df.drop(columns=["monthly_average"]).merge(monthly_avg_after, on="meter_id")

    # Encode customer_type numerically to support ML models
    customer_type_mapping = {"residential": 0, "commercial": 1, "industrial": 2}
    df["customer_type_code"] = df["customer_type"].map(customer_type_mapping)

    # Persist area-level history information for offline analysis
    area_history.to_csv(
        os.path.join(os.path.dirname(output_path), "area_history.csv"), index=False
    )

    # Save the full smart meter dataset
    df.to_csv(output_path, index=False)

    return df


if __name__ == "__main__":
    dataset = generate_smart_meter_data()
    print(f"Generated dataset with shape: {dataset.shape}")
    print(f"Unique meters: {dataset['meter_id'].nunique()}")
    print("\nArea distribution:")
    print(dataset.groupby("area")["meter_id"].nunique())
    print("\nTransformer distribution:")
    print(dataset.groupby("transformer_id")["meter_id"].nunique())
    print("\nCustomer type distribution:")
    print(dataset["customer_type"].value_counts())
    print(dataset.head())

