"""Run K-Means, Agglomerative (Ward), and DBSCAN across Iris and Wine datasets."""

from pathlib import Path
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.datasets import load_iris, load_wine
from sklearn.preprocessing import StandardScaler

from src.metrics import evaluate_clustering
from src.plotting import (
    plot_metrics_comparison,
    plot_pca_clusters,
    plot_silhouette_and_dendrogram,
)


def run_dataset(name: str, x_raw, y_true, dbscan_eps: float, dbscan_min_samples: int):
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x_raw)

    n_classes = len(set(y_true))
    models = {
        "K-Means": KMeans(n_clusters=n_classes, random_state=42, n_init=10),
        "Agglomerative": AgglomerativeClustering(n_clusters=n_classes, linkage="ward"),
        "DBSCAN": DBSCAN(eps=dbscan_eps, min_samples=dbscan_min_samples),
    }

    rows = []
    preds = {}
    for algo_name, model in models.items():
        y_pred = model.fit_predict(x_scaled)
        preds[algo_name] = y_pred
        rows.append(evaluate_clustering(name, algo_name, x_scaled, y_pred, y_true))

    return x_scaled, preds, rows


def main() -> None:
    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)

    iris = load_iris()
    wine = load_wine()

    x_iris, preds_iris, rows_iris = run_dataset("Iris", iris.data, iris.target, dbscan_eps=0.5, dbscan_min_samples=5)
    x_wine, preds_wine, rows_wine = run_dataset("Wine", wine.data, wine.target, dbscan_eps=2.3, dbscan_min_samples=5)

    df = pd.DataFrame(rows_iris + rows_wine)
    csv_path = results_dir / "metrics_summary.csv"
    df.to_csv(csv_path, index=False)

    print("\n=== Clustering Benchmark Summary ===")
    print(df.to_string(index=False))
    print(f"\nSaved {csv_path}")

    plot_pca_clusters(x_iris, iris.target, preds_iris, "Iris", results_dir / "pca_clusters_iris.png")
    plot_metrics_comparison(df, results_dir / "metrics_comparison.png")
    plot_silhouette_and_dendrogram(x_iris, preds_iris["K-Means"], results_dir / "diagnostics_iris.png")


if __name__ == "__main__":
    main()
