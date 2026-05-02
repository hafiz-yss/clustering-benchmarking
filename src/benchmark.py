"""Run K-Means, Agglomerative (Ward), and DBSCAN on the Iris dataset."""

import numpy as np
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler


def main() -> None:
    iris = load_iris()
    x_scaled = StandardScaler().fit_transform(iris.data)

    models = {
        "K-Means": KMeans(n_clusters=3, random_state=42, n_init=10),
        "Agglomerative": AgglomerativeClustering(n_clusters=3, linkage="ward"),
        "DBSCAN": DBSCAN(eps=0.5, min_samples=5),
    }

    for name, model in models.items():
        labels = model.fit_predict(x_scaled)
        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        n_noise = int(np.sum(labels == -1))
        print(f"{name:14s}: {n_clusters} clusters, {n_noise} noise points")


if __name__ == "__main__":
    main()
