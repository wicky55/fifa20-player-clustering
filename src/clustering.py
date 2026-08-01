"""Clustering pipeline, model comparison and validation."""
import time
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.cluster import KMeans, MiniBatchKMeans, AgglomerativeClustering, DBSCAN
from sklearn.mixture import GaussianMixture
from sklearn.metrics import (silhouette_score, davies_bouldin_score,
                             calinski_harabasz_score, adjusted_rand_score,
                             normalized_mutual_info_score)

from src import config


def make_preprocessor(n_components=0.90, seed=config.SEED):
    """Scale then PCA.

    Scaling is mandatory: k-means minimises squared Euclidean distance, so any
    column with a wider numeric range silently dominates the objective.
    PCA to 90% variance decorrelates the heavily-correlated skill block and
    softens the curse of dimensionality that makes distances in 33-D less
    discriminative than they look.
    """
    return Pipeline([("scale", StandardScaler()),
                     ("pca", PCA(n_components=n_components, random_state=seed))])


def safe_silhouette(X, labels, seed=config.SEED, sample=config.SILHOUETTE_SAMPLE):
    """Silhouette on a subsample.

    silhouette_score is O(n^2) in time and memory: at n=18,000 the pairwise
    distance matrix is ~2.6 GB and will freeze a laptop. sklearn's sample_size
    argument exists for exactly this. Reported values carry sampling noise, so
    never compare two models on a silhouette difference in the third decimal.
    """
    labels = np.asarray(labels)
    if len(set(labels[labels >= 0])) < 2:
        return np.nan
    return float(silhouette_score(X, labels, sample_size=min(sample, len(X)),
                                  random_state=seed))


def k_diagnostics(Z, k_range=config.K_RANGE, seed=config.SEED):
    """Inertia, silhouette, Davies-Bouldin and Calinski-Harabasz across k.

    Four criteria because the elbow alone is subjective -- inertia falls
    monotonically by construction, so 'the elbow' is often whatever the analyst
    wants it to be. Agreement between independent criteria is the real signal.
    """
    rows = []
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(Z)
        rows.append({"k": k, "inertia": km.inertia_,
                     "silhouette": safe_silhouette(Z, km.labels_, seed),
                     "davies_bouldin": davies_bouldin_score(Z, km.labels_),
                     "calinski_harabasz": calinski_harabasz_score(Z, km.labels_)})
    return pd.DataFrame(rows)


def suggest_k(diag):
    """Rank candidates by averaged normalised rank across the three real criteria.

    Silhouette and Calinski-Harabasz: higher is better. Davies-Bouldin: lower.
    Inertia is excluded because it always improves with k and would pick k_max.
    This is a suggestion to sanity-check, not an oracle -- interpretability of
    the resulting clusters outranks any of these numbers.
    """
    d = diag.copy()
    d["r_sil"] = d["silhouette"].rank(ascending=False)
    d["r_ch"] = d["calinski_harabasz"].rank(ascending=False)
    d["r_db"] = d["davies_bouldin"].rank(ascending=True)
    d["mean_rank"] = d[["r_sil", "r_ch", "r_db"]].mean(axis=1)
    return int(d.sort_values("mean_rank").iloc[0]["k"]), d.sort_values("mean_rank")


def candidate_models(k, seed=config.SEED, n_rows=None):
    """The model zoo for the comparison report, with complexity notes.

    KMeans           O(n*k*i*d)  - fast, assumes roughly spherical equal-size blobs
    MiniBatchKMeans  O(b*k*i*d)  - same idea, sublinear in n; slight quality cost
    GaussianMixture  O(n*k*d^2)  - soft assignment, allows elongated clusters
    Agglomerative    O(n^2 d) time, O(n^2) memory - MUST be subsampled at 18k
    DBSCAN           O(n log n) with an index, but degrades badly in high dim
    """
    models = {
        "KMeans": KMeans(n_clusters=k, n_init=10, random_state=seed),
        "MiniBatchKMeans": MiniBatchKMeans(n_clusters=k, n_init=10, batch_size=1024,
                                           random_state=seed),
        "GaussianMixture": GaussianMixture(n_components=k, covariance_type="full",
                                           n_init=3, random_state=seed),
        "Agglomerative(Ward)": AgglomerativeClustering(n_clusters=k, linkage="ward"),
        "DBSCAN": DBSCAN(eps=1.6, min_samples=12),
    }
    return models


def compare_models(Z, k, position_groups=None, seed=config.SEED):
    """Fit every candidate and score it. Returns (table, labels_by_model)."""
    rng = np.random.default_rng(seed)
    rows, all_labels = [], {}
    for name, model in candidate_models(k, seed).items():
        Zi, idx = Z, np.arange(len(Z))
        note = ""
        if name.startswith("Agglomerative") and len(Z) > config.AGGLOM_SAMPLE:
            idx = rng.choice(len(Z), config.AGGLOM_SAMPLE, replace=False)
            Zi = Z[idx]
            note = f"fitted on {config.AGGLOM_SAMPLE} sampled rows (O(n^2) memory)"
        t0 = time.perf_counter()
        labels = (model.fit_predict(Zi) if hasattr(model, "fit_predict")
                  else model.fit(Zi).predict(Zi))
        secs = time.perf_counter() - t0

        n_found = len(set(labels[labels >= 0]))
        row = {"model": name, "k_requested": k, "clusters_found": n_found,
               "noise_points": int((labels < 0).sum()),
               "silhouette": safe_silhouette(Zi, labels, seed),
               "davies_bouldin": (davies_bouldin_score(Zi, labels)
                                  if n_found > 1 else np.nan),
               "calinski_harabasz": (calinski_harabasz_score(Zi, labels)
                                     if n_found > 1 else np.nan),
               "fit_seconds": secs, "note": note}
        if position_groups is not None and n_found > 1:
            pg = np.asarray(position_groups)[idx]
            row["ari_vs_position"] = adjusted_rand_score(pg, labels)
            row["nmi_vs_position"] = normalized_mutual_info_score(pg, labels)
        rows.append(row)
        all_labels[name] = (labels, idx)
    return pd.DataFrame(rows), all_labels


def stability(Z, k, n_repeats=5, frac=0.8, seed=config.SEED):
    """Bootstrap agreement: refit on subsamples, compare on the overlap.

    A clustering that reshuffles when you drop 20% of the data is not describing
    structure in the population, it is describing this particular sample. Mean
    pairwise ARI above ~0.75 is reassuring. This check is missing from most
    write-ups and is the fastest way to show you understand that clustering has
    no test set.
    """
    rng = np.random.default_rng(seed)
    n = len(Z)
    runs = []
    for r in range(n_repeats):
        idx = rng.choice(n, int(frac * n), replace=False)
        lab = KMeans(n_clusters=k, n_init=10, random_state=seed + r).fit_predict(Z[idx])
        runs.append(pd.Series(lab, index=idx))
    scores = []
    for i in range(len(runs)):
        for j in range(i + 1, len(runs)):
            common = runs[i].index.intersection(runs[j].index)
            if len(common) > 50:
                scores.append(adjusted_rand_score(runs[i][common], runs[j][common]))
    return float(np.mean(scores)), float(np.std(scores)), scores


def profile_clusters(X, labels, meta=None, extra_cols=("Overall", "Age", "WageEur")):
    """Mean attribute profile per cluster, plus the most distinctive attributes.

    Distinctiveness is the z-score of a cluster's mean against the population
    mean, which is what makes a cluster nameable. Raw means alone are not enough:
    every cluster has high ShortPassing because every footballer does.
    """
    df = X.copy()
    df["cluster"] = np.asarray(labels)
    prof = df.groupby("cluster").mean(numeric_only=True)
    pop_mu, pop_sd = X.mean(), X.std().replace(0, 1)
    z = (prof - pop_mu) / pop_sd

    summary = []
    for c in prof.index:
        top = z.loc[c].sort_values(ascending=False)
        row = {"cluster": c, "n": int((df["cluster"] == c).sum()),
               "strongest": ", ".join(top.head(4).index),
               "weakest": ", ".join(top.tail(3).index[::-1])}
        if meta is not None:
            m = meta.loc[np.asarray(labels) == c]
            for col in extra_cols:
                if col in m.columns:
                    row[f"mean_{col}"] = round(float(pd.to_numeric(m[col],
                                                     errors="coerce").mean()), 1)
            if "PositionGroup" in m.columns and len(m):
                vc = m["PositionGroup"].value_counts(normalize=True)
                row["top_position"] = f"{vc.index[0]} ({vc.iloc[0]:.0%})"
        summary.append(row)
    return prof, z, pd.DataFrame(summary).set_index("cluster")
