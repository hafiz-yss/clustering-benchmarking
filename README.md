# clustering-benchmarking

Comparative study of three clustering paradigms — **K-Means** (centroid-based), **Agglomerative Clustering** (Ward hierarchical), and **DBSCAN** (density-based) — evaluated across **9 internal and external clustering metrics** on the **Iris** (`150 × 4`) and **Wine** (`178 × 13`) datasets.

The main goal was to implement the external metrics from scratch using **Hungarian optimal label matching** (`scipy.optimize.linear_sum_assignment`) and see where unsupervised geometric scores (Silhouette, Davies-Bouldin, Calinski-Harabasz) agree or disagree with ground-truth agreement metrics (ARI, NMI, Purity, Weighted Accuracy, Weighted F1, Weighted F0.5).

## Project Structure

```text
.
├── requirements.txt
├── results/
│   ├── metrics_summary.csv
│   ├── metrics_comparison.png
│   ├── pca_clusters_iris.png
│   └── diagnostics_iris.png
└── src/
    ├── benchmark.py          # StandardScaler + K-Means / Ward / DBSCAN runner
    ├── metrics.py            # Hungarian label matching + 9 internal/external metrics
    └── plotting.py           # PCA cluster projections, metric bars, silhouette & dendrogram
```

## Running Locally

```bash
pip install -r requirements.txt
python -m src.benchmark
```

Both Iris and Wine are bundled with `scikit-learn`, so no external downloads are required. Features are standardized (`StandardScaler`) prior to clustering.

## Results Summary

| Dataset | Algorithm | Clusters | Noise | Silhouette ↑ | Davies-Bouldin ↓ | Calinski-Harabasz ↑ | ARI ↑ | NMI ↑ | Purity ↑ | Weighted F1 ↑ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Iris | K-Means (`k=3`) | 3 | 0 | 0.4599 | 0.8336 | 241.90 | **0.6201** | 0.6595 | **0.8333** | **0.8332** |
| Iris | Agglomerative (Ward) | 3 | 0 | 0.4467 | 0.8035 | 222.72 | 0.6153 | **0.6755** | 0.8267 | 0.8194 |
| Iris | DBSCAN (`eps=0.5`) | 2 | 34 | **0.6559** | **0.4942** | **343.97** | 0.4421 | 0.5114 | 0.7241 | 0.6263 |
| Wine | K-Means (`k=3`) | 3 | 0 | 0.2849 | 1.3892 | **70.94** | **0.8975** | **0.8759** | **0.9663** | **0.9660** |
| Wine | Agglomerative (Ward) | 3 | 0 | 0.2774 | 1.4186 | 67.65 | 0.7899 | 0.7865 | 0.9270 | 0.9256 |
| Wine | DBSCAN (`eps=2.3`) | 2 | 42 | **0.3307** | **1.1815** | 70.47 | 0.3838 | 0.4764 | 0.6912 | 0.5789 |

![Metrics Comparison](results/metrics_comparison.png)

![Iris PCA Projections](results/pca_clusters_iris.png)

![Silhouette and Ward Dendrogram](results/diagnostics_iris.png)

## Key Takeaways

- **Internal metrics can mislead when noise points are dropped**: On both Iris and Wine, DBSCAN achieves the highest Silhouette (`0.6559` / `0.3307`) and lowest Davies-Bouldin Index (`0.4942` / `1.1815`) — yet scores worst on every ground-truth metric. By marking `22.7%` of Iris (`34/150`) and `23.6%` of Wine (`42/178`) as noise and merging the two overlapping classes into one cluster, DBSCAN artificially inflates geometric separation on the remaining core points.
- **High dimensionality compresses Silhouette even for near-perfect partitions**: On 13-dimensional Wine, K-Means recovers **96.63%** of true cultivar labels (`ARI = 0.8975`, `Weighted F1 = 0.9660`), even though its Silhouette score (`0.2849`) looks much weaker than on Iris (`0.4599`).
- **K-Means vs. Ward Agglomerative**: Both perform closely on Iris (`83.3%` vs. `82.7%` accuracy, with Ward slightly ahead on NMI `0.6755` vs. `0.6595`), while K-Means pulls ahead cleanly on 13D Wine (`96.6%` vs. `92.7%` accuracy, `+0.108` ARI).
- **Why Hungarian matching matters**: Clustering algorithms output arbitrary cluster IDs (`0, 1, 2`), so accuracy and F-beta scores require solving a linear assignment problem (`linear_sum_assignment`) against the true label confusion matrix before scoring.
