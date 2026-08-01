# FIFA 20 Player Skill Clustering (PRCP-1004)

Unsupervised analysis of the FIFA 20 career-mode player dataset: a full data
analysis report, skill-based clustering of outfield players, and defensible
answers to the three questions in the brief.

# The three questions

| Question | Answer | Where |
|---|---|---|
| Top 10 countries by player count | [fill from notebook cell 7] | Cell 7 |
| Age after which players stop improving | [fill in] | Cells 8&ndash;9 |
| Highest paid offensive role: ST / RW / LW | [fill in] | Cells 10&ndash;11 |

Each answer comes with the caveat that makes it honest. The country count measures
representation in EA's licensed leagues, not football development. The improvement
age is read from remaining growth headroom rather than a raw age-versus-rating
curve, because that curve is confounded by survivorship. The wage comparison is
repeated within overall-rating bands, because clubs sign strikers as marquee
players and raw medians confuse role with squad status.

# Clustering approach

Features: 29 skill attributes plus weak foot, preferred foot and the two work-rate
components. Deliberately **excluded**: `Overall`, `Potential`, `Position`, `Value`
and `Wage`. The brief is explicit that the goal is to cluster on skillset rather
than talent tier, and any of those columns reintroduces the ordering it asks us to
avoid.

Goalkeepers are removed. Their outfield attributes are near-zero across the board,
so including them produces a first split of keepers versus everyone that swamps
every interesting distinction.

Two feature spaces are compared:

- **Column-scaled** &mdash; standard `StandardScaler`. Retains overall quality as the
  dominant axis, so clusters partly reflect ability.
- **Row-standardised** &mdash; each player z-scored across their own attributes. Removes
  their general level and leaves the *shape* of the profile. This is what
  "cluster on skillset" actually requires, and the comparison between the two is
  the most interesting result in the project.

Validation without ground truth: silhouette, Davies-Bouldin and Calinski-Harabasz
across k; bootstrap stability (mean pairwise ARI on 80% subsamples); and an
external check against true position groups via ARI, legitimate because position
was never used as a feature.

# Results

| Model | Silhouette | Davies-Bouldin | ARI vs position | Fit time |
|---|---|---|---|---|
| KMeans | [fill from reports/model_comparison.csv] | | | |
| MiniBatchKMeans | | | | |
| GaussianMixture | | | | |
| Agglomerative (Ward) | | | | |
| DBSCAN | | | | |

**Recommended for production:** [fill in]

Full analysis: `reports/model_comparison_report.md` and `reports/challenges_report.md`

# Install

```bash
python -m venv venv
venv\Scripts\activate            # Windows
pip install --upgrade pip
pip install -r requirements-dev.txt
python -m ipykernel install --user --name fifa20 --display-name "Python (FIFA20)"
```

Place `players_20.csv` directly inside `dataset/`.

# Usage

```bash
jupyter lab                      # run notebooks/FIFA20_Complete.ipynb top to bottom
python -m pytest tests/ -v
python app.py                    # optional explorer at http://127.0.0.1:5000
```

# Project structure

```
src/config.py        paths, seeds, attribute groups
src/data_loader.py   schema resolution, positional-rating parsing
src/features.py      unit detection, encoding, matrix construction, row scaling
src/analysis.py      the three brief questions, with statistical tests
src/clustering.py    preprocessing, k selection, model comparison, stability
src/plots.py         every figure
src/persist.py       save and load the fitted bundle
app.py               optional player style explorer
```

# Known limitations

- Ratings are EA's subjective assessments, not measured performance. Conclusions
  describe the game's model of football, which correlates with reality but is not
  reality.
- Clustering has no ground truth. Internal indices measure geometric separation,
  not whether the groups mean anything; interpretability carries equal weight.
- Country counts are shaped by which leagues EA licenses.
- Wage analysis is cross-sectional. It cannot separate role premium from
  transfer-market timing or contract age.

# License

MIT. See `LICENSE`.
