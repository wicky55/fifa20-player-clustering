# Model comparison report - PRCP-1004 FIFA 20

## What is being compared and how it is scored
Clustering has no labels, so no accuracy exists. Five criteria are used instead:

| Criterion | Meaning | Direction |
|---|---|---|
| Silhouette | separation vs cohesion, on a 5000-row subsample | higher better |
| Davies-Bouldin | average similarity between a cluster and its nearest neighbour | lower better |
| Calinski-Harabasz | between-cluster over within-cluster dispersion | higher better |
| ARI vs position group | agreement with true positions, which were never a feature | higher better |
| Fit time | practical cost | lower better |

Feature space: **row-standardised**, 33 attributes reduced to
15 principal components. k = 2, chosen by averaged rank across the
three internal indices and confirmed by cluster interpretability.

## Results

| model               |   k_requested |   clusters_found |   noise_points |   silhouette |   davies_bouldin |   calinski_harabasz |   fit_seconds | note                                        |   ari_vs_position |   nmi_vs_position |
|:--------------------|--------------:|-----------------:|---------------:|-------------:|-----------------:|--------------------:|--------------:|:--------------------------------------------|------------------:|------------------:|
| KMeans              |             2 |                2 |              0 |       0.2233 |           1.6172 |           5630.2    |        0.5891 |                                             |            0.1495 |            0.1383 |
| MiniBatchKMeans     |             2 |                2 |              0 |       0.2144 |           1.6618 |           5520.5    |        1.3358 |                                             |            0.1196 |            0.0955 |
| GaussianMixture     |             2 |                2 |              0 |       0.182  |           1.9053 |           4118.89   |        1.2571 |                                             |            0.3379 |            0.4076 |
| Agglomerative(Ward) |             2 |                2 |              0 |       0.1917 |           1.7471 |           1733.97   |        4.6634 | fitted on 6000 sampled rows (O(n^2) memory) |            0.2329 |            0.275  |
| DBSCAN              |             2 |                6 |          15254 |      -0.3406 |           2.564  |             87.4688 |       10.4445 |                                             |           -0.0128 |            0.0587 |

## Stability
Bootstrap agreement across 5 refits on 80% subsamples: mean pairwise ARI
**0.953 +/- 0.032** (stable). A partition that reshuffles under
resampling describes the sample rather than the population, so this check does the
job a test set would in supervised work.

## Recommendation for production
**KMeans** is recommended, not because it scored highest on every index but
because it is the only strong performer that also assigns new players in constant
time via `predict`. Agglomerative clustering has no predict method and costs
O(n^2) memory, so it had to be fitted on a
6,000-row subsample. Gaussian mixtures scored comparably and
offer soft assignment, which is a genuine advantage for players who sit between
two styles; it is the right choice if the downstream use needs membership
probabilities rather than a single label.

DBSCAN failed, and that is a result worth reporting. It found
6 clusters
and labelled
15,254 players
as noise. Density-based methods degrade in high dimensions, where pairwise
distances concentrate and no single `eps` suits regions of differing density.

## Caveats
- Internal indices measure geometric separation, not meaning. They cannot tell you
  whether a cluster corresponds to a real footballing role.
- Silhouette is computed on a subsample and carries sampling noise. Differences in
  the third decimal are not differences.
- k-means assumes roughly spherical, comparably sized clusters. Playing styles are
  neither, which is part of why absolute silhouette values here are modest.
