"""
End-to-end pipeline orchestration for the Power Theft Detection platform.

Usage (from project root):
    python -m src.run_pipeline
    python src/run_pipeline.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

# Ensure project root is on path when run as script
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _step(name: str, fn) -> None:
    print(f"\n{'=' * 60}\n  {name}\n{'=' * 60}")
    t0 = time.perf_counter()
    fn()
    print(f"  Completed in {time.perf_counter() - t0:.1f}s")


def run_full_pipeline(skip_gnn: bool = False) -> None:
    """Execute all analytics modules in dependency order."""
    from src.generate_dataset import generate_smart_meter_data
    from src.anomaly_detection import load_dataset, run_isolation_forest, print_suspicious_meters
    from src.model_experiments import train_and_evaluate_classifiers, run_kmeans_and_pca
    from src.transformer_analysis import run_transformer_analysis
    from src.behavioral_pattern_engine import run_behavioral_analysis
    from src.risk_fusion import run_risk_fusion
    from src.explainability import run_explainability
    from src.theft_cluster_detection import detect_theft_clusters

    _step("1/9 — Generate synthetic dataset", lambda: generate_smart_meter_data())

    def _anomaly():
        df = load_dataset()
        df = run_isolation_forest(df)
        print_suspicious_meters(df)

    _step("2/9 — Isolation Forest anomaly detection", _anomaly)
    _step("3/9 — Classical ML experiments", train_and_evaluate_classifiers)
    _step("4/9 — K-Means + PCA profiling", run_kmeans_and_pca)

    if not skip_gnn:
        def _gnn():
            from src.gnn_detection import main as gnn_main

            gnn_main()

        _step("5/9 — GNN topology-aware detection", _gnn)
    else:
        print("\n  [Skipped GNN — use --skip-gnn only if torch-geometric unavailable]")

    df = load_dataset()

    _step("6/9 — Transformer energy balance analysis", lambda: run_transformer_analysis(df))
    _step("7/9 — Behavioral pattern intelligence", lambda: run_behavioral_analysis(df))
    _step("8/9 — Multi-view risk fusion", lambda: run_risk_fusion(df))
    _step("9/9 — Explainability + theft cluster detection", lambda: (
        run_explainability(df),
        detect_theft_clusters(),
    ))

    print(f"\n{'=' * 60}")
    print("  Pipeline complete. Launch dashboard:")
    print("    streamlit run dashboard/Home.py")
    print(f"{'=' * 60}\n")


if __name__ == "__main__":
    skip = "--skip-gnn" in sys.argv
    run_full_pipeline(skip_gnn=skip)
