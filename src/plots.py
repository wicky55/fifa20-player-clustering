"""All figures. Every function saves to reports/figures and returns the figure."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from src import config

PALETTE = ["#1B5E8C", "#C8862A", "#2A7A52", "#8C3A5A", "#5B4B8A",
           "#B4552C", "#2E7D8C", "#7A6A2A"]
sns.set_theme(style="whitegrid", context="notebook")


def _save(fig, name):
    if name:
        fig.savefig(config.FIGURES_DIR / name, dpi=140, bbox_inches="tight")
    return fig


def missingness(df, name="missingness.png", top=30):
    frac = (df.isna().mean().sort_values(ascending=False).head(top) * 100)
    frac = frac[frac > 0]
    fig, ax = plt.subplots(figsize=(9, max(3, .32 * len(frac))))
    if frac.empty:
        ax.text(.5, .5, "no missing values", ha="center"); ax.axis("off")
    else:
        ax.barh(frac.index[::-1], frac.values[::-1], color=PALETTE[0])
        ax.set_xlabel("% missing")
    ax.set_title("missing values by column")
    return _save(fig, name)


def distributions(df, name="distributions.png"):
    cols = [c for c in ("Age", "Overall", "Potential", "HeightCm", "WeightKg",
                        "LogValueEur", "LogWageEur", "GrowthHeadroom")
            if c in df.columns]
    fig, axes = plt.subplots(2, 4, figsize=(18, 8))
    for ax, c in zip(axes.ravel(), cols):
        sns.histplot(pd.to_numeric(df[c], errors="coerce").dropna(), bins=40,
                     ax=ax, color=PALETTE[0])
        ax.set_title(c, fontsize=11)
    for ax in axes.ravel()[len(cols):]:
        ax.axis("off")
    fig.suptitle("univariate distributions  (value and wage shown on a log scale)",
                 fontsize=12)
    fig.tight_layout()
    return _save(fig, name)


def top_countries_bar(table, name="top_countries.png"):
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.barh(table["Nationality"][::-1], table["Players"][::-1], color=PALETTE[0])
    for y, v in enumerate(table["Players"][::-1]):
        ax.text(v + max(table["Players"]) * .01, y, str(v), va="center", fontsize=9)
    ax.set(xlabel="players in dataset", title="top 10 countries by player count")
    return _save(fig, name)


def age_curves(rating_curve, headroom_curve, stop_age=None, name="age_curves.png"):
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    axes[0].plot(rating_curve["Age"], rating_curve["mean"], "-o", ms=4,
                 color=PALETTE[0], label="mean overall")
    axes[0].fill_between(rating_curve["Age"],
                         rating_curve["mean"] - rating_curve["std"],
                         rating_curve["mean"] + rating_curve["std"],
                         alpha=.18, color=PALETTE[0])
    axes[0].set(xlabel="age", ylabel="overall", title="overall vs age (confounded by survivorship)")
    axes[0].legend(fontsize=9)

    axes[1].plot(headroom_curve["Age"], headroom_curve["median"], "-o", ms=4,
                 color=PALETTE[1], label="median (potential - overall)")
    axes[1].axhline(0, ls="--", c="k", lw=1)
    if stop_age:
        axes[1].axvline(stop_age, ls=":", c=PALETTE[2], lw=2)
        axes[1].annotate(f"headroom exhausted\nat age {stop_age}", (stop_age, 
                         headroom_curve["median"].max() * .6),
                         xytext=(8, 0), textcoords="offset points",
                         fontsize=10, color=PALETTE[2])
    axes[1].set(xlabel="age", ylabel="rating points of headroom",
                title="remaining growth headroom (bias-free)")
    axes[1].legend(fontsize=9)
    fig.tight_layout()
    return _save(fig, name)


def offensive_wages(sub, piv, wage_col="WageEur", name="offensive_wages.png"):
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    order = sub.groupby("Role")[wage_col].median().sort_values(ascending=False).index
    sns.boxplot(data=sub, x="Role", y=wage_col, order=order, ax=axes[0],
                palette=PALETTE[:3], showfliers=False)
    axes[0].set(yscale="log", title="wage by offensive role (log scale, raw)",
                xlabel="", ylabel="weekly wage (EUR)")

    roles = [c for c in ("Striker", "Right winger", "Left winger") if c in piv.columns]
    for i, r in enumerate(roles):
        axes[1].plot(piv.index, piv[r], "-o", ms=5, color=PALETTE[i], label=r)
    axes[1].set(xlabel="overall rating band", ylabel="median wage (EUR)",
                title="same comparison, holding overall rating constant")
    axes[1].legend(fontsize=9)
    fig.tight_layout()
    return _save(fig, name)


def skill_correlation(X, name="skill_correlation.png"):
    corr = X.corr()
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(corr, cmap="RdBu_r", center=0, square=True, linewidths=.3,
                cbar_kws={"shrink": .7}, ax=ax)
    ax.set_title("skill attribute correlation  (dense blocks = redundancy PCA will absorb)")
    return _save(fig, name)


def k_diagnostics_plot(diag, chosen=None, name="k_diagnostics.png"):
    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    specs = [("inertia", "inertia (elbow) - always falls, never trust alone", False),
             ("silhouette", "silhouette - higher better", True),
             ("davies_bouldin", "Davies-Bouldin - lower better", False),
             ("calinski_harabasz", "Calinski-Harabasz - higher better", True)]
    for ax, (col, title, _) in zip(axes.ravel(), specs):
        ax.plot(diag["k"], diag[col], "-o", ms=5, color=PALETTE[0])
        if chosen:
            ax.axvline(chosen, ls=":", c=PALETTE[1], lw=2)
        ax.set(xlabel="k", title=title)
    fig.suptitle("choosing k: agreement between independent criteria is the signal",
                 fontsize=12)
    fig.tight_layout()
    return _save(fig, name)


def pca_scree(pipeline, name="pca_scree.png"):
    pca = pipeline.named_steps["pca"]
    ev = pca.explained_variance_ratio_
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
    axes[0].bar(range(1, len(ev) + 1), ev * 100, color=PALETTE[0])
    axes[0].set(xlabel="component", ylabel="% variance", title="scree")
    axes[1].plot(range(1, len(ev) + 1), np.cumsum(ev) * 100, "-o", ms=4,
                 color=PALETTE[1])
    axes[1].axhline(90, ls="--", c="k", lw=1)
    axes[1].set(xlabel="components", ylabel="cumulative %", title="cumulative variance")
    fig.tight_layout()
    return _save(fig, name)


def cluster_scatter(Z, labels, meta=None, embedding=None, name="cluster_scatter.png"):
    """Left: PCA space (where clustering happened). Right: UMAP, if available.

    Clustering must happen in PCA or original space, never on t-SNE/UMAP
    coordinates: those methods distort global distance to preserve local
    neighbourhoods, so cluster shapes there are partly artefacts of the
    projection. Use them to look, not to fit.
    """
    labels = np.asarray(labels)
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    for i, c in enumerate(sorted(set(labels))):
        m = labels == c
        axes[0].scatter(Z[m, 0], Z[m, 1], s=6, alpha=.5,
                        color=PALETTE[i % len(PALETTE)], label=f"cluster {c}")
    axes[0].set(xlabel="PC1", ylabel="PC2", title="clusters in PCA space (fitted here)")
    axes[0].legend(fontsize=8, markerscale=2)

    if embedding is not None:
        for i, c in enumerate(sorted(set(labels))):
            m = labels == c
            axes[1].scatter(embedding[m, 0], embedding[m, 1], s=6, alpha=.5,
                            color=PALETTE[i % len(PALETTE)])
        axes[1].set(title="UMAP projection (for viewing only)")
    elif meta is not None and "PositionGroup" in meta:
        for i, g in enumerate(sorted(meta["PositionGroup"].unique())):
            m = (meta["PositionGroup"] == g).values
            axes[1].scatter(Z[m, 0], Z[m, 1], s=6, alpha=.5,
                            color=PALETTE[i % len(PALETTE)], label=g)
        axes[1].set(xlabel="PC1", ylabel="PC2", title="same space, coloured by true position")
        axes[1].legend(fontsize=8, markerscale=2)
    fig.tight_layout()
    return _save(fig, name)


def cluster_radar(z_profile, name="cluster_radar.png", n_attrs=12):
    """Radar of the most discriminative attributes per cluster."""
    spread = z_profile.abs().max(axis=0).sort_values(ascending=False)
    attrs = list(spread.head(n_attrs).index)
    ang = np.linspace(0, 2 * np.pi, len(attrs), endpoint=False).tolist()
    ang += ang[:1]
    ncol = min(4, len(z_profile))
    nrow = int(np.ceil(len(z_profile) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.3 * ncol, 4.3 * nrow),
                             subplot_kw=dict(polar=True), squeeze=False)
    for ax, (c, row) in zip(axes.ravel(), z_profile.iterrows()):
        vals = row[attrs].tolist(); vals += vals[:1]
        col = PALETTE[int(c) % len(PALETTE)]
        ax.plot(ang, vals, color=col, lw=2)
        ax.fill(ang, vals, color=col, alpha=.22)
        ax.set_xticks(ang[:-1]); ax.set_xticklabels(attrs, fontsize=7)
        ax.set_title(f"cluster {c}", fontsize=11, pad=14)
        ax.set_ylim(min(-2.2, z_profile[attrs].min().min()),
                    max(2.2, z_profile[attrs].max().max()))
    for ax in axes.ravel()[len(z_profile):]:
        ax.axis("off")
    fig.suptitle("cluster profiles as z-scores against the population mean", fontsize=12)
    fig.tight_layout()
    return _save(fig, name)


def model_comparison_plot(tbl, name="model_comparison.png"):
    d = tbl.dropna(subset=["silhouette"]).sort_values("silhouette")
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.4))
    axes[0].barh(d["model"], d["silhouette"], color=PALETTE[0])
    axes[0].set(title="silhouette (higher better)")
    axes[1].barh(d["model"], d["davies_bouldin"], color=PALETTE[1])
    axes[1].set(title="Davies-Bouldin (lower better)")
    if "ari_vs_position" in d:
        axes[2].barh(d["model"], d["ari_vs_position"], color=PALETTE[2])
        axes[2].set(title="ARI vs true position group")
    fig.tight_layout()
    return _save(fig, name)
