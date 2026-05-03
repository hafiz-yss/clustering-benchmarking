"""Calm, harmonious Matplotlib charts for the clustering benchmark."""

from pathlib import Path
from typing import Dict
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, linkage, set_link_color_palette
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_samples, silhouette_score

# Calm, colorblind-safe slate / blue / teal palette
CLUSTER_COLORS = {
    0: "#2563eb",  # Royal blue
    1: "#0f766e",  # Deep teal
    2: "#475569",  # Slate
    3: "#6366f1",  # Muted indigo (fallback)
    -1: "#64748b",  # Muted gray (DBSCAN noise)
}

ALGO_COLORS = {
    "K-Means": "#2563eb",
    "Agglomerative": "#475569",
    "DBSCAN": "#94a3b8",
}


def plot_pca_clusters(
    x_scaled: np.ndarray,
    y_true: np.ndarray,
    predictions: Dict[str, np.ndarray],
    dataset_name: str,
    output_path: Path,
) -> None:
    """2x2 PCA projection comparing ground truth against all three algorithms."""
    pca = PCA(n_components=2, random_state=42)
    x_pca = pca.fit_transform(x_scaled)
    var = pca.explained_variance_ratio_ * 100

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 9.2), dpi=160)
    panels = [
        (axes[0, 0], y_true, "Ground Truth Labels"),
        (axes[0, 1], predictions["K-Means"], "K-Means (k = 3)"),
        (axes[1, 0], predictions["Agglomerative"], "Agglomerative (Ward, k = 3)"),
        (axes[1, 1], predictions["DBSCAN"], "DBSCAN (Density-Based)"),
    ]

    for ax, labels, title in panels:
        for lbl in np.unique(labels):
            mask = labels == lbl
            name = "Noise" if lbl == -1 else f"Cluster {lbl}"
            color = CLUSTER_COLORS.get(int(lbl), "#94a3b8")
            marker = "x" if lbl == -1 else "o"
            ax.scatter(
                x_pca[mask, 0],
                x_pca[mask, 1],
                c=color,
                label=name,
                marker=marker,
                alpha=0.55 if lbl == -1 else 0.85,
                edgecolors="white" if lbl != -1 else None,
                linewidths=0.4,
                s=48,
            )
        ax.set_title(title, fontsize=11)
        ax.set_xlabel(f"PC1 ({var[0]:.1f}% var)")
        ax.set_ylabel(f"PC2 ({var[1]:.1f}% var)")
        ax.grid(True, alpha=0.4)
        ax.legend(fontsize=8.5, loc="best")

    fig.suptitle(f"Clustering Results on {dataset_name} Dataset (2D PCA Projection)", fontsize=12.5, y=0.995)
    plt.tight_layout()
    plt.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {output_path}")


def plot_metrics_comparison(df: pd.DataFrame, output_path: Path) -> None:
    """Side-by-side grouped bar chart of key internal & external metrics on Iris and Wine."""
    metrics = ["silhouette", "ari", "nmi", "purity", "weighted_f1"]
    metric_labels = ["Silhouette", "ARI", "NMI", "Purity", "Weighted F1"]
    algos = ["K-Means", "Agglomerative", "DBSCAN"]
    datasets = ["Iris", "Wine"]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0), dpi=160)
    x = np.arange(len(metrics))
    width = 0.25

    for ax, ds in zip(axes, datasets):
        sub = df[df["dataset"] == ds]
        for idx, algo in enumerate(algos):
            row = sub[sub["algorithm"] == algo].iloc[0]
            vals = [0.0 if pd.isna(row[m]) else float(row[m]) for m in metrics]
            offset = (idx - 1) * width
            bars = ax.bar(
                x + offset,
                vals,
                width,
                label=algo,
                color=ALGO_COLORS[algo],
                edgecolor="#334155",
                linewidth=0.4,
            )
            for bar, m_key in zip(bars, metrics):
                raw_val = row[m_key]
                txt = "N/A" if pd.isna(raw_val) else f"{float(raw_val):.2f}"
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.02,
                    txt,
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                )

        ax.set_title(f"{ds} Dataset — Clustering Metrics")
        ax.set_ylabel("Score (Higher is Better)")
        ax.set_xticks(x)
        ax.set_xticklabels(metric_labels, fontsize=9.5)
        ax.set_ylim(0, 1.18)
        ax.grid(axis="y", alpha=0.45)
        ax.legend(loc="upper center", ncol=3, fontsize=8.5)

    plt.tight_layout()
    plt.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {output_path}")


def plot_silhouette_and_dendrogram(
    x_scaled: np.ndarray,
    kmeans_labels: np.ndarray,
    output_path: Path,
) -> None:
    """1x2 diagnostic plot: K-Means per-sample silhouette + Ward hierarchical dendrogram on Iris."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.0), dpi=160)

    # Left: Silhouette profile for K-Means
    sil_vals = silhouette_samples(x_scaled, kmeans_labels)
    sil_avg = silhouette_score(x_scaled, kmeans_labels)
    y_lower = 8
    for i in range(3):
        c_sil = np.sort(sil_vals[kmeans_labels == i])
        y_upper = y_lower + len(c_sil)
        color = CLUSTER_COLORS[i]
        ax1.fill_betweenx(np.arange(y_lower, y_upper), 0, c_sil, facecolor=color, edgecolor=color, alpha=0.8)
        ax1.text(-0.06, y_lower + 0.5 * len(c_sil), f"C{i}", va="center", fontsize=9)
        y_lower = y_upper + 8

    ax1.axvline(x=sil_avg, color="#dc2626", linestyle="--", lw=1.4, label=f"Mean Silhouette = {sil_avg:.3f}")
    ax1.set_title("Silhouette Profile — K-Means (Iris)")
    ax1.set_xlabel("Silhouette Coefficient")
    ax1.set_ylabel("Cluster Samples")
    ax1.set_xlim(-0.15, 0.85)
    ax1.set_yticks([])
    ax1.grid(axis="x", alpha=0.45)
    ax1.legend(loc="lower right", fontsize=8.5)

    # Right: Ward Dendrogram
    set_link_color_palette(["#2563eb", "#0f766e", "#475569"])
    Z = linkage(x_scaled, method="ward")
    dendrogram(
        Z,
        ax=ax2,
        truncate_mode="lastp",
        p=24,
        leaf_rotation=90,
        leaf_font_size=8,
        show_contracted=True,
        color_threshold=10,
        above_threshold_color="#64748b",
    )
    ax2.axhline(y=10, color="#dc2626", linestyle="--", lw=1.3, label="3-Cluster Cut (d = 10)")
    ax2.set_title("Ward Linkage Dendrogram (Iris)")
    ax2.set_xlabel("Sample / Merged Cluster Size")
    ax2.set_ylabel("Ward Distance")
    ax2.grid(axis="y", alpha=0.4)
    ax2.legend(loc="upper right", fontsize=8.5)

    plt.tight_layout()
    plt.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {output_path}")
