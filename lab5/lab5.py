"""Лабораторная работа № 5. Кластеризация графов KEGG, вариант 7."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import Birch, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


FOLDER = Path(__file__).resolve().parent
SEED = 42
MIN_CLUSTER_SHARE = 0.02
COLUMNS = [
    "Pathway", "Nodes", "Edges", "ConnectedComponents", "Diameter", "Radius",
    "ShortestPath", "CharacteristicPathLength", "AvgNumNeighbours",
    "IsolatedNodes", "NumberOfSelfLoops", "MultiEdgeNodePair",
    "NeighborhoodConnectivity", "Outdegree", "Stress", "SelfLoops",
    "PartnerOfMultiEdgedNodePairs", "EdgeCount", "BetweennessCentrality",
    "Indegree", "Eccentricity", "ClosenessCentrality",
    "AverageShortestPathLength", "ClusteringCoefficient",
]
LOG_COLUMNS = ["Nodes", "Edges", "ShortestPath", "MultiEdgeNodePair", "Stress"]


def load_data():
    data = pd.read_csv(FOLDER / "kegg_directed.data", header=None, names=COLUMNS)
    features = data.drop(columns=[
        "Pathway", "NumberOfSelfLoops", "SelfLoops", "IsolatedNodes",
        "Radius", "Indegree",
    ])
    features[LOG_COLUMNS] = np.log1p(features[LOG_COLUMNS])
    scaled = StandardScaler().fit_transform(features)
    return data, scaled


def compare_models(scaled, sample):
    rows = []
    best_labels = None
    best_score = -np.inf
    for k in range(2, 7):
        models = [
            ("K-means", "-", KMeans(n_clusters=k, n_init=10, random_state=SEED)),
            ("BIRCH", "2.5", Birch(n_clusters=k, threshold=2.5)),
            ("BIRCH", "1.5", Birch(n_clusters=k, threshold=1.5)),
            ("GMM", "diag", GaussianMixture(
                n_components=k, covariance_type="diag", n_init=2, random_state=SEED,
            )),
        ]
        for name, parameter, model in models:
            labels = model.fit_predict(scaled)
            sample_labels = labels[sample]
            _, counts = np.unique(labels, return_counts=True)
            found = len(counts)
            min_share = counts.min() / len(labels)
            accepted = found == k and min_share >= MIN_CLUSTER_SHARE
            sample_clusters = len(np.unique(sample_labels))
            if 2 <= sample_clusters < len(sample_labels):
                score = silhouette_score(scaled[sample], sample_labels)
            else:
                score = np.nan
            rows.append((name, parameter, k, found, min_share, accepted, score))
            print(f"{name:8s} {parameter:4s} k={k}  clusters={found}  min={min_share:.2%}  silhouette={score:.4f}", flush=True)
            if accepted and score > best_score:
                best_score = score
                best_labels = labels

    results = pd.DataFrame(rows, columns=["algorithm", "parameter", "k", "clusters", "min_share", "accepted", "silhouette"])
    if best_labels is None:
        raise ValueError("Не найдено разбиение с кластерами нужного размера")
    return results, best_labels


def plot_results(results, scaled, labels, sample, output):
    fig, ax = plt.subplots(figsize=(8, 3.6), layout="constrained")
    for (name, parameter), group in results.groupby(["algorithm", "parameter"], sort=False):
        label = f"{name}, threshold={parameter}" if name == "BIRCH" else name
        ax.plot(group["k"], group["silhouette"], marker="o", label=label)
    rejected = results.loc[~results["accepted"]]
    ax.scatter(rejected["k"], rejected["silhouette"], marker="x", color="black", label="Кластер меньше 2 %")
    ax.set(xticks=range(2, 7), xlabel="Заданное число кластеров k", ylabel="Silhouette")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.savefig(output / "silhouette.png", dpi=180)
    plt.close(fig)

    pca = PCA(n_components=2)
    points = pca.fit(scaled).transform(scaled[sample])
    fig, ax = plt.subplots(figsize=(8, 3.6), layout="constrained")
    for cluster in np.unique(labels):
        mask = labels[sample] == cluster
        ax.scatter(points[mask, 0], points[mask, 1], s=9, alpha=0.5, label=f"Кластер {cluster + 1}")
    ax.set(xlabel="Первая главная компонента", ylabel="Вторая главная компонента")
    ax.legend(markerscale=2)
    fig.savefig(output / "clusters.png", dpi=180)
    plt.close(fig)
    print("Доля дисперсии двух компонент:", round(pca.explained_variance_ratio_.sum(), 4))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=FOLDER / "results")
    output = parser.parse_args().output_dir
    output.mkdir(parents=True, exist_ok=True)

    data, scaled = load_data()
    print(f"Строк: {len(data)}, признаков после обработки: {scaled.shape[1]}")
    sample = np.random.default_rng(SEED).choice(len(data), size=3000, replace=False)
    with threadpool_limits(limits=4):
        results, labels = compare_models(scaled, sample)
        plot_results(results, scaled, labels, sample, output)

    best = results.loc[results.loc[results["accepted"], "silhouette"].idxmax()]
    print("\nЛучшая настройка:\n", best.to_string())
    results.to_csv(output / "experiments.csv", index=False)
    groups = data.assign(Cluster=labels + 1)
    print("\nРазмеры и медианы кластеров:")
    print(groups.groupby("Cluster").agg(
        count=("Pathway", "size"), nodes=("Nodes", "median"),
        edges=("Edges", "median"), clustering=("ClusteringCoefficient", "median"),
    ).to_string())
    groups[["Pathway", "Cluster"]].to_csv(output / "clusters.csv", index=False)


if __name__ == "__main__":
    main()

