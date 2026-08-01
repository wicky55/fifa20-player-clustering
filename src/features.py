"""Cleaning, encoding and feature-matrix construction."""
import numpy as np
import pandas as pd

from src import config


def normalise_height(series):
    """Return height in centimetres whatever the source format.

    The brief says height is in inches; players_20.csv ships height_cm. FIFA-19
    era files sometimes carry strings like 5'11. Detect rather than assume: a
    hard-coded x2.54 on data already in centimetres produces 450 cm footballers
    and nobody notices until the boxplot looks absurd.
    """
    if series.dtype == object or pd.api.types.is_string_dtype(series):
        s = series.astype("string").str.strip()
        feet_inch = s.str.extract(r"^(\d)['\u2019](\d{1,2})", expand=True)
        if feet_inch[0].notna().any():
            return (pd.to_numeric(feet_inch[0]) * 12 +
                    pd.to_numeric(feet_inch[1])) * 2.54
        series = pd.to_numeric(s.str.extract(r"(\d+\.?\d*)", expand=False),
                               errors="coerce")
    series = pd.to_numeric(series, errors="coerce")
    med = series.median()
    if pd.isna(med):
        return series
    if med > 120:                 # already centimetres
        return series
    if 50 < med < 90:             # inches
        return series * 2.54
    return series                 # unrecognised: leave alone, flag in the report


def normalise_weight(series):
    """Return weight in kilograms whatever the source format."""
    if series.dtype == object or pd.api.types.is_string_dtype(series):
        s = series.astype("string").str.strip()
        is_lbs = s.str.contains("lb", case=False, na=False).any()
        series = pd.to_numeric(s.str.extract(r"(\d+\.?\d*)", expand=False),
                               errors="coerce")
        if is_lbs:
            return series * 0.453592
    series = pd.to_numeric(series, errors="coerce")
    med = series.median()
    if pd.notna(med) and med > 120:      # pounds
        return series * 0.453592
    return series


def parse_money(series):
    """Handle both numeric euros and shorthand strings like EUR67.5M / 565K."""
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")
    s = series.astype("string").str.replace(r"[^0-9KMkm.]", "", regex=True)
    mult = np.where(s.str.contains("M|m", na=False), 1e6,
           np.where(s.str.contains("K|k", na=False), 1e3, 1.0))
    num = pd.to_numeric(s.str.replace(r"[KMkm]", "", regex=True), errors="coerce")
    return num * mult


WORKRATE_MAP = {"low": 0.0, "medium": 0.5, "high": 1.0}


def split_work_rate(series):
    """'High/ Medium' -> two encoded columns, per the brief's 0 / 0.5 / 1 scheme."""
    s = series.astype("string").str.lower().str.replace(" ", "", regex=False)
    parts = s.str.split("/", n=1, expand=True)
    att = parts[0].map(WORKRATE_MAP)
    dfn = parts[1].map(WORKRATE_MAP) if parts.shape[1] > 1 else pd.Series(np.nan, index=s.index)
    return att, dfn


def primary_position(series):
    """First listed position. players_20.csv stores 'RW, ST, CF' in one field."""
    return (series.astype("string").str.split(",").str[0]
            .str.strip().str.upper())


POS_TO_GROUP = {p: g for g, plist in config.POSITION_GROUPS.items() for p in plist}


def position_group(primary):
    return primary.map(POS_TO_GROUP).fillna("Other")


def engineer(df):
    """Full cleaning pass. Returns a new frame; never mutates the input."""
    out = df.copy()

    if "HeightRaw" in out:
        out["HeightCm"] = normalise_height(out["HeightRaw"])
    if "WeightRaw" in out:
        out["WeightKg"] = normalise_weight(out["WeightRaw"])
    for col in ("ValueEur", "WageEur"):
        if col in out:
            out[col] = parse_money(out[col])

    if "PreferredFoot" in out:      # brief: 0 = left, 1 = right
        out["PreferredFoot"] = (out["PreferredFoot"].astype("string").str.lower()
                                .map({"left": 0.0, "right": 1.0}))
    if "WorkRate" in out:
        out["AttackWorkRate"], out["DefenseWorkRate"] = split_work_rate(out["WorkRate"])

    if "PlayerPositions" in out:
        out["PrimaryPosition"] = primary_position(out["PlayerPositions"])
        out["PositionGroup"] = position_group(out["PrimaryPosition"])
        out["IsGoalkeeper"] = out["PrimaryPosition"].eq("GK")
    else:
        out["IsGoalkeeper"] = False

    # log1p because value and wage are extremely right-skewed and contain zeros
    for col in ("ValueEur", "WageEur"):
        if col in out:
            out[f"Log{col}"] = np.log1p(out[col].clip(lower=0))

    if {"Potential", "Overall"} <= set(out.columns):
        out["GrowthHeadroom"] = out["Potential"] - out["Overall"]

    return out


def available_features(df):
    """Which of the brief's features actually survived loading."""
    wanted = config.SKILL_ATTRS + config.EXTRA_FEATURES
    return [c for c in wanted if c in df.columns]


def build_matrix(df, feature_cols=None, drop_goalkeepers=True,
                 max_missing_frac=0.02):
    """Assemble the clustering matrix.

    Overall, Potential, Position, Value and Wage are absent by construction: the
    brief states the aim is to cluster on skillset, not talent tier, and any of
    those columns would reintroduce the quality ordering it asks us to avoid.

    Goalkeepers are dropped by default. Their outfield attributes are near-zero
    across the board, so keeping them produces a first split of
    'keepers vs everyone' that swamps every genuinely interesting distinction.
    """
    feature_cols = feature_cols or available_features(df)
    work = df.copy()
    n0 = len(work)

    if drop_goalkeepers and "IsGoalkeeper" in work:
        work = work.loc[~work["IsGoalkeeper"]].copy()
    n1 = len(work)

    X = work[feature_cols].apply(pd.to_numeric, errors="coerce")
    frac = X.isna().mean()
    keep = frac[frac <= max_missing_frac].index.tolist()
    dropped_cols = sorted(set(feature_cols) - set(keep))

    X = X[keep]
    before = len(X)
    mask = X.notna().all(axis=1)
    X, work = X.loc[mask], work.loc[mask]

    info = {"rows_input": n0, "rows_after_gk_drop": n1, "rows_final": len(X),
            "goalkeepers_removed": n0 - n1, "rows_dropped_missing": before - len(X),
            "features_used": keep, "features_dropped": dropped_cols}
    return X.astype("float32"), work.reset_index(drop=True), info


def row_standardise(X):
    """Z-score each PLAYER across their own attributes, not each column.

    THE KEY IDEA IN THIS PROJECT. Column scaling keeps the dominant axis of
    variation -- overall quality -- because a great player is above average at
    nearly everything. Cluster on that and you get talent tiers, which is exactly
    what the brief tells us not to produce. Row scaling removes each player's
    general level and leaves the SHAPE of their profile: what they are relatively
    good at. That shape is playing style.

    Run both and compare. The difference is the most interesting finding here.
    """
    arr = X.to_numpy(dtype="float32")
    mu = arr.mean(axis=1, keepdims=True)
    sd = arr.std(axis=1, keepdims=True)
    sd[sd == 0] = 1.0
    return pd.DataFrame((arr - mu) / sd, index=X.index, columns=X.columns)
