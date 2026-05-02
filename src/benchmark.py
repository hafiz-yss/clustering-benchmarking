"""Run K-Means, Agglomerative (Ward), and DBSCAN with 9 evaluation metrics."""

import pandas as pd
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler

from src.metrics import evaluate_clustering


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
    iris = load_iris()
    _, _, rows_iris = run_dataset("Iris", iris.data, iris.target, dbscan_eps=0.5, dbscan_min_samples=5)
    df = pd.DataFrame(rows_iris)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
