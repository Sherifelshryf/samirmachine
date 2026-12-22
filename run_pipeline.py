"""
Command-line runner for the full RFM segmentation pipeline.

Usage
-----
    python run_pipeline.py              # use the recommended k (elbow method)
    python run_pipeline.py --k 4        # train with a specific number of clusters
    python run_pipeline.py --no-charts  # skip the static PNG charts

It loads the real dataset, cleans it, builds RFM features, evaluates
candidate k values, trains and saves the K-Means model, and writes CSV
reports to outputs/reports and PNG charts to outputs/charts.
"""

from __future__ import annotations

import argparse
import sys

from src.config import CHARTS_DIR, K_MAX, K_MIN, MODEL_PATH, REPORTS_DIR
from src.data_loader import DatasetNotFoundError, DatasetValidationError
from src.evaluation import interpret_silhouette
from src.pipeline import evaluate_candidates, export_reports, get_model, prepare_data, segment_customers


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--k", type=int, default=None, help="number of clusters (default: recommended)")
    parser.add_argument("--k-min", type=int, default=K_MIN)
    parser.add_argument("--k-max", type=int, default=K_MAX)
    parser.add_argument("--no-charts", action="store_true", help="skip static PNG charts")
    args = parser.parse_args(argv)

    try:
        print("[1/6] Loading and cleaning the dataset ...")
        data = prepare_data()
    except (DatasetNotFoundError, DatasetValidationError) as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        return 1
    print(f"      raw rows: {data.report.raw_rows:,} -> clean rows: {data.report.clean_rows:,}"
          f" | customers: {len(data.rfm):,}")

    print(f"[2/6] Evaluating k = {args.k_min}..{args.k_max} ...")
    try:
        metrics, rec = evaluate_candidates(data.rfm, args.k_min, args.k_max)
    except ValueError as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        return 1
    print(metrics.round(3).to_string(index=False))
    print(f"      elbow k = {rec['elbow_k']}, best silhouette k = {rec['best_silhouette_k']}"
          f" -> recommended k = {rec['recommended_k']} ({rec['reason']})")

    k = args.k if args.k is not None else rec["recommended_k"]
    print(f"[3/6] Training / loading K-Means with k = {k} ...")
    try:
        model, trained = get_model(data.rfm, data.fingerprint, k=k)
    except ValueError as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        return 1
    print(f"      {'trained and saved' if trained else 'loaded existing'} model: {MODEL_PATH}")

    print("[4/6] Labelling segments ...")
    result = segment_customers(data.rfm, model)
    sil = result.quality["silhouette"]
    print(f"      silhouette = {sil:.3f} ({interpret_silhouette(sil)})")
    cols = ["Segment", "Customers", "CustomerShare", "AvgRecency", "AvgFrequency", "AvgMonetary", "RevenueShare"]
    print(result.summary[cols].round(1).to_string(index=False))

    print("[5/6] Writing CSV reports ...")
    for path in export_reports(data, result, metrics, REPORTS_DIR):
        print(f"      {path.relative_to(REPORTS_DIR.parent.parent)}")

    if args.no_charts:
        print("[6/6] Skipping charts.")
    else:
        print("[6/6] Writing static charts ...")
        from src.visualization import save_static_charts
        for path in save_static_charts(data.clean, result.segmented, metrics, result.summary, CHARTS_DIR):
            print(f"      {path.relative_to(CHARTS_DIR.parent.parent)}")
    print("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
