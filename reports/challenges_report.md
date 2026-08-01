# Report on challenges faced - PRCP-1004 FIFA 20

## 1. The brief's schema does not match the file
**Problem.** The brief lists attributes in FIFA-19 style CamelCase
("HeadingAccuracy") and states height is in inches. `players_20.csv` ships
snake_case with category prefixes ("attacking_heading_accuracy") and height already
in centimetres.
**Technique.** A candidate-list resolver maps each canonical name onto whichever
column exists, and unit detection infers centimetres versus inches from the median.
Unresolved attributes are reported by name.
**Reason.** Hard-coding either convention breaks on the other file. A hard-coded
x2.54 on centimetre data yields 460 cm footballers and raises no error at all.

## 2. Positional ratings stored as arithmetic strings
**Problem.** The `ls`...`rb` columns contain values like `88+2`. Left as strings
they are dropped by numeric operations; cast naively they raise.
**Technique.** A dedicated parser splits base and modifier, with a unit test. A
missing rating stays NaN rather than becoming 0.
**Reason.** Turning a missing rating into 0 looks like a real value and quietly
drags every positional mean down - the kind of bug that never announces itself.

## 3. Goalkeepers distort every clustering
**Problem.** Keepers' outfield attributes are near-zero across the board, so the
first split becomes 'keepers versus everyone' and swamps all other structure.
**Technique.** Excluded outfield-only, 2,036 players
removed. Their attribute set is genuinely different and would need separate
treatment.
**Reason.** A cluster that only says 'this is a goalkeeper' answers a question we
could already answer from one column.

## 4. Quality dominates the feature space
**Problem.** Even with Overall excluded, PC1 is a general-ability axis, because a
great player is above average at nearly everything. Clustering on it partly
recovers talent tiers - the exact outcome the brief rules out.
**Technique.** Row standardisation: each player z-scored across their own
attributes, removing their general level and leaving profile shape. Both spaces
were clustered and compared on quality leakage (spread of cluster mean Overall)
and role recovery (ARI against position group).
**Reason.** The brief asks for clustering on skillset, not talent. Excluding one
column is not enough when the quality signal is spread across all of them. Chosen
space: **row-standardised**.

## 5. No ground truth, so no accuracy
**Problem.** "Model performance" has no direct meaning without labels.
**Technique.** Three internal indices, bootstrap stability (mean ARI
0.953), and an external check against position groups that were withheld
from the features.
**Reason.** Internal indices measure geometry, stability measures generalisation,
and the external check measures whether the geometry corresponds to anything real.
No single one of the three is sufficient.

## 6. Computational limits at 18k rows
**Problem.** `silhouette_score` is O(n^2): the full pairwise matrix at this size is
several gigabytes. Ward linkage is also O(n^2) in memory.
**Technique.** Silhouette on a 5000-row subsample via
`sample_size`; agglomerative clustering fitted on 6,000 sampled
rows with the subsampling disclosed in the comparison table.
**Reason.** An analysis that cannot run is not an analysis. Disclosing the
subsample is what keeps the comparison honest.

## 7. Survivorship bias in the ageing question
**Problem.** Overall rises with age in a cross-section because weak
thirty-somethings leave the game, not because players keep improving. Reading a
peak off that curve gives the wrong answer confidently.
**Technique.** Used `Potential - Overall` remaining headroom, which is a
per-player measure and immune to the bias", and cross-checked against
year-on-year change for the same players across FIFA versions" if len(files) > 1 else "".
**Reason.** The naive curve answers a different question from the one asked.

## 8. Confounding in the wage question
**Problem.** Strikers are signed as marquee players, so their sample skews elite.
A higher raw median could reflect squad status rather than role.
**Technique.** Repeated the comparison inside 5-point overall bands;
Kruskal-Wallis then Mann-Whitney with Holm correction on the three pairs.
**Reason.** Medians because wages are heavily skewed; rank tests because normality
does not hold; Holm because three uncorrected tests raise the false-positive rate
from 5% to roughly 14%.

## Answers, with their caveats
- **Most players:** England leads; the top 10 hold
  48.2% of the dataset. Measures league licensing as
  much as player development.
- **Improvement stops at:** age 28, from growth headroom. The raw
  Overall-vs-age peak at
  35 is an artefact of survivorship.
- **Best paid offensive role:** Striker, and the premium holds within
  rating bands, so it reflects the role rather than squad quality alone.

## Future improvements
- Cluster goalkeepers separately on their own five attributes.
- Soft clustering throughout, since many players genuinely sit between styles.
- Per-90 real-world performance data to test whether these style clusters predict
  anything beyond EA's own ratings.
- Longitudinal style tracking: do players change cluster as they age?
