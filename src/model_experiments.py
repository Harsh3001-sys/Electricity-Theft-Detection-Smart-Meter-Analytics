import json
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.cluster import KMeans

from .anomaly_detection import load_dataset, run_isolation_forest


def prepare_supervised_dataset(test_size: float = 0.25, random_state: int = 42):
    """
    Prepare a simple supervised dataset using anomaly flags as proxy labels.

    We use the Isolation Forest output as a weak label:
    - 1  -> normal reading
    - -1 -> anomalous reading

    The goal is not perfect ground truth, but to demonstrate standard
    ML pipeline concepts (train/test split, multiple algorithms, metrics).
    """
    df = load_dataset()
    df = run_isolation_forest(df)

    feature_columns = [
        "daily_consumption",
        "night_consumption",
        "monthly_average",
        "is_weekend",
        "customer_type_code",
        "area_athi",
    ]

    X = df[feature_columns].values
    # Binary target: 1 for anomaly, 0 for normal
    y = (df["anomaly_flag"] == -1).astype(int).values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    return X_train, X_test, y_train, y_test, feature_columns


def train_and_evaluate_classifiers():
    """
    Train a few classic ML classifiers and print basic metrics.

    Algorithms:
    - Logistic Regression
    - k-Nearest Neighbours
    - Support Vector Machine (RBF kernel)
    - Random Forest
    """
    X_train, X_test, y_train, y_test, feature_columns = prepare_supervised_dataset()

    models: Dict[str, Pipeline] = {
        "LogisticRegression": Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=200)),
            ]
        ),
        "KNN": Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("clf", KNeighborsClassifier(n_neighbors=7)),
            ]
        ),
        "SVM_RBF": Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("clf", SVC(kernel="rbf", gamma="scale")),
            ]
        ),
        "RandomForest": Pipeline(
            steps=[
                ("clf", RandomForestClassifier(n_estimators=200, random_state=42)),
            ]
        ),
    }

    all_reports: Dict[str, Dict] = {}

    for name, pipe in models.items():
        print(f"\n=== Training {name} ===")
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)

        print("\nConfusion matrix (rows=true, cols=pred):")
        print(confusion_matrix(y_test, y_pred))

        report = classification_report(y_test, y_pred, output_dict=True)
        print("\nClassification report:")
        print(classification_report(y_test, y_pred, digits=3))

        all_reports[name] = report

    # Persist metrics to JSON for later inspection
    with open("data/model_metrics.json", "w", encoding="utf-8") as f:
        json.dump(all_reports, f, indent=2)

    print("\nSaved detailed metrics to data/model_metrics.json")


def run_kmeans_and_pca(n_clusters: int = 4, random_state: int = 42):
    """
    Run K-Means clustering and PCA to profile typical consumption patterns.

    This is purely exploratory and unsupervised:
    - K-Means clusters readings into a few behaviour types.
    - PCA reduces the feature space to 2D for simple plotting.
    """
    df = load_dataset()

    feature_columns = [
        "daily_consumption",
        "night_consumption",
        "monthly_average",
        "is_weekend",
        "customer_type_code",
        "area_athi",
    ]
    X = df[feature_columns].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    kmeans = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    cluster_labels = kmeans.fit_predict(X_scaled)

    pca = PCA(n_components=2, random_state=random_state)
    X_pca = pca.fit_transform(X_scaled)

    df_out = df.copy()
    df_out["cluster_label"] = cluster_labels
    df_out["pca_1"] = X_pca[:, 0]
    df_out["pca_2"] = X_pca[:, 1]

    df_out.to_csv("data/cluster_profiles.csv", index=False)

    print(
        "Saved clustering and PCA projections to data/cluster_profiles.csv "
        "for downstream visualisation (e.g., scatter plots coloured by cluster)."
    )


if __name__ == "__main__":
    train_and_evaluate_classifiers()
    run_kmeans_and_pca()

