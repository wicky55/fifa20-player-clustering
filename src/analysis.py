"""The three questions the brief asks, answered defensibly."""
import numpy as np
import pandas as pd
from scipy import stats

from src import config


# ------------------------------------------------------- Q1: countries
def top_countries(df, n=10, population=None):
    """Rank-ordered list of countries by player count.

    Reads as 'which countries produce the most players at this level', but what
    it actually measures is representation in EA's licensed leagues. A country
    whose domestic league is unlicensed is under-counted regardless of how many
    footballers it produces. Say so in the report; the raw count is still the
    answer to the question as asked.
    """
    counts = (df["Nationality"].value_counts().rename_axis("Nationality")
              .reset_index(name="Players"))
    counts["Rank"] = counts["Players"].rank(ascending=False, method="min").astype(int)
    counts["ShareOfDataset"] = (counts["Players"] / len(df) * 100).round(2)
    out = counts.head(n)[["Rank", "Nationality", "Players", "ShareOfDataset"]]
    if population:
        out = out.copy()
        out["PlayersPerMillion"] = [
            round(p / population[c] * 1e6, 2) if c in population else np.nan
            for c, p in zip(out["Nationality"], out["Players"])]
    return out.reset_index(drop=True)


# ------------------------------------------------------- Q2: age and improvement
def age_rating_curve(df):
    """Mean and median Overall by age, with counts so thin cells are visible."""
    g = (df.groupby("Age")["Overall"]
         .agg(n="count", mean="mean", median="median", std="std").reset_index())
    return g[g["n"] >= 10]


def growth_headroom_curve(df):
    """Potential minus Overall by age -- the honest version of the question.

    A cross-sectional Overall-vs-age curve rises into the thirties, but not
    because players keep improving: weak thirty-somethings are released and
    vanish from the dataset, so the survivors pull the average up. That is
    survivorship bias and it will make you report the wrong answer.

    Potential - Overall is a per-player measure of remaining headroom, immune to
    that bias. The age where it flattens near zero is where the game stops
    expecting improvement, which is what the brief is really asking.
    """
    if "GrowthHeadroom" not in df.columns:
        raise KeyError("run features.engineer() first")
    g = (df.groupby("Age")["GrowthHeadroom"]
         .agg(n="count", mean="mean", median="median").reset_index())
    return g[g["n"] >= 10]


def stops_improving_age(headroom_curve, threshold=0.5):
    """First age at which median remaining headroom stays below `threshold`."""
    c = headroom_curve.sort_values("Age")
    below = c[c["median"] <= threshold]
    if below.empty:
        return None
    for age in below["Age"]:
        rest = c[c["Age"] >= age]
        if (rest["median"] <= threshold).all():
            return int(age)
    return int(below["Age"].iloc[0])


def within_player_growth(df_all):
    """Year-on-year Overall change for the SAME player, if several versions load.

    This is the gold-standard answer: it measures actual development rather than
    comparing different people of different ages. Needs players_15..players_20.
    """
    need = {"PlayerId", "FifaVersion", "Overall", "Age"}
    if not need <= set(df_all.columns) or df_all["FifaVersion"].nunique() < 2:
        return None
    d = df_all[list(need)].dropna().sort_values(["PlayerId", "FifaVersion"])
    d["delta"] = d.groupby("PlayerId")["Overall"].diff()
    d = d.dropna(subset=["delta"])
    g = (d.groupby("Age")["delta"].agg(n="count", mean="mean", median="median")
         .reset_index())
    return g[g["n"] >= 20]


# ------------------------------------------------------- Q3: offensive pay
OFFENSIVE = {"ST": "Striker", "RW": "Right winger", "LW": "Left winger"}


def offensive_pay(df, wage_col="WageEur"):
    """Raw wage comparison for ST / RW / LW, with a rank-based significance test.

    Median, not mean: wages are extremely right-skewed, so a handful of
    superstars move the mean far more than they move the typical player's pay.
    Kruskal-Wallis rather than ANOVA for the same reason -- it compares
    distributions by rank and assumes neither normality nor equal variance.
    """
    d = df[df["PrimaryPosition"].isin(OFFENSIVE)].copy()
    d["Role"] = d["PrimaryPosition"].map(OFFENSIVE)
    d = d[pd.to_numeric(d[wage_col], errors="coerce").fillna(0) > 0]

    table = (d.groupby("Role")[wage_col]
             .agg(n="count", median="median", mean="mean", p75=lambda s: s.quantile(.75),
                  p95=lambda s: s.quantile(.95), max="max").round(0)
             .sort_values("median", ascending=False))
    groups = [g[wage_col].values for _, g in d.groupby("Role")]
    h, p = stats.kruskal(*groups) if len(groups) > 2 else (np.nan, np.nan)
    return table, {"kruskal_H": round(float(h), 3), "p_value": float(p),
                   "significant_at_5pct": bool(p < 0.05)}, d


def offensive_pay_controlled(d, wage_col="WageEur", band=5):
    """Wages by role WITHIN overall-rating bands.

    THE CONFOUND: clubs buy strikers as marquee signings, so the striker sample
    contains more elite players than the winger sample. A higher striker median
    could reflect that composition rather than any premium for the role. Holding
    Overall roughly constant is what turns a correlation into a defensible claim.
    """
    d = d.copy()
    d["OverallBand"] = (d["Overall"] // band * band).astype(int)
    piv = (d.pivot_table(index="OverallBand", columns="Role", values=wage_col,
                         aggfunc="median")
           .join(d.groupby("OverallBand").size().rename("n_in_band")))
    piv = piv[piv["n_in_band"] >= 30]

    roles = [c for c in ("Striker", "Right winger", "Left winger") if c in piv.columns]
    wins = {r: 0 for r in roles}
    for _, row in piv[roles].iterrows():
        if row.notna().all():
            wins[row.idxmax()] += 1
    return piv.round(0), wins


def pairwise_wage_tests(d, wage_col="WageEur"):
    """Mann-Whitney U on each role pair, Holm-corrected for three comparisons.

    Three tests on the same data inflate the false-positive rate from 5% to
    about 14%. Holm correction fixes that and costs nothing.
    """
    roles = sorted(d["Role"].unique())
    rows = []
    for i in range(len(roles)):
        for j in range(i + 1, len(roles)):
            a = d.loc[d["Role"] == roles[i], wage_col].values
            b = d.loc[d["Role"] == roles[j], wage_col].values
            u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
            rows.append({"pair": f"{roles[i]} vs {roles[j]}", "U": u, "p_raw": p,
                         "median_diff": float(np.median(a) - np.median(b))})
    out = pd.DataFrame(rows).sort_values("p_raw").reset_index(drop=True)
    m = len(out)
    out["p_holm"] = [min(1.0, (m - i) * p) for i, p in enumerate(out["p_raw"])]
    out["p_holm"] = out["p_holm"].cummax()
    out["significant"] = out["p_holm"] < 0.05
    return out
