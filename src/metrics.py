"""Internal and external clustering evaluation metrics with Hungarian label matching."""

from typing import Dict
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    silhouette_score,
)


def map_cluster_labels(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """
    Maps arbitrary cluster IDs to ground-truth class IDs via the Hungarian
    algorithm (linear_sum_assignment), leaving DBSCAN noise points (-1) unmapped.
    """
    mask = y_pred != -1
    yt = y_true[mask]
    yp = y_pred[mask]

    if len(yp) == 0:
        return np.full_like(y_pred, -1)

    unique_pred = np.unique(yp)
    unique_true = np.unique(yt)
    size = max(len(unique_pred), len(unique_true))

    cost = np.zeros((size, size), dtype=int)
    for i, p in enumerate(unique_pred):
        for j, t in enumerate(unique_true):
            cost[i, j] = int(np.sum((yp == p) & (yt == t)))

    row_ind, col_ind = linear_sum_assignment(-cost)
    mapping = {
        unique_pred[r]: unique_true[c]
        for r, c in zip(row_ind, col_ind)
        if r < len(unique_pred) and c < len(unique_true)
    }
    return np.array([mapping.get(p, -1) for p in y_pred])


def purity_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Computes cluster purity over non-noise points."""
    mask = y_pred != -1
    yt = y_true[mask]
    yp = y_pred[mask]
    if len(yt) == 0:
        return 0.0

    total = 0
    for cluster in np.unique(yp):
        labels = yt[yp == cluster]
        if len(labels) > 0:
            total += int(np.bincount(labels).max())
    return total / len(yt)


def weighted_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Accuracy over non-noise points after optimal Hungarian label mapping."""
    mask = y_pred != -1
    if not np.any(mask):
        return 0.0
    mapped = map_cluster_labels(y_true, y_pred)
    return float(np.mean(y_true[mask] == mapped[mask]))


def weighted_fbeta(y_true: np.ndarray, y_pred: np.ndarray, beta: float = 1.0) -> float:
    """Support-weighted F-beta score over non-noise points after optimal mapping."""
    mask = y_pred != -1
    yt = y_true[mask]
    yp_mapped = map_cluster_labels(y_true, y_pred)[mask]
    if len(yt) == 0:
        return 0.0

    classes = np.unique(yt)
    f_scores = []
    weights = []
    b2 = beta ** 2

    for cls in classes:
        tp = int(np.sum((yp_mapped == cls) & (yt == cls)))
        fp = int(np.sum((yp_mapped == cls) & (yt != cls)))
        fn = int(np.sum((yp_mapped != cls) & (yt == cls)))

        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        denom = b2 * prec + rec
        f_val = (1 + b2) * prec * rec / denom if denom > 0 else 0.0

        f_scores.append(f_val)
        weights.append(int(np.sum(yt == cls)))

    return float(np.average(f_scores, weights=weights))


def evaluate_clustering(
    dataset_name: str,
    algo_name: str,
    x_scaled: np.ndarray,
    y_pred: np.ndarray,
    y_true: np.ndarray,
) -> Dict[str, object]:
    """Computes 3 internal and 6 external clustering metrics."""
    valid_mask = y_pred != -1
    x_valid = x_scaled[valid_mask]
    y_valid = y_pred[valid_mask]
    n_clusters = int(len(np.unique(y_valid)))
    n_noise = int(np.sum(~valid_mask))

    if n_clusters > 1:
        sil = round(float(silhouette_score(x_valid, y_valid)), 4)
        dbi = round(float(davies_bouldin_score(x_valid, y_valid)), 4)
        chi = round(float(calinski_harabasz_score(x_valid, y_valid)), 2)
    else:
        sil = np.nan
        dbi = np.nan
        chi = np.nan

    return {
        "dataset": dataset_name,
        "algorithm": algo_name,
        "clusters_found": n_clusters,
        "noise_points": n_noise,
        "silhouette": sil,
        "davies_bouldin": dbi,
        "calinski_harabasz": chi,
        "ari": round(float(adjusted_rand_score(y_true, y_pred)), 4),
        "nmi": round(float(normalized_mutual_info_score(y_true, y_pred)), 4),
        "purity": round(purity_score(y_true, y_pred), 4),
        "weighted_accuracy": round(weighted_accuracy(y_true, y_pred), 4),
        "weighted_f1": round(weighted_fbeta(y_true, y_pred, beta=1.0), 4),
        "weighted_f05": round(weighted_fbeta(y_true, y_pred, beta=0.5), 4),
    }
