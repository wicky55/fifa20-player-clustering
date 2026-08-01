"""Loading and schema normalisation.

THE PROBLEM THIS MODULE SOLVES: the project brief lists attributes in FIFA-19
style CamelCase ("HeadingAccuracy", "Height in inches"), but players_20.csv from
the FIFA 20 complete player dataset ships snake_case with category prefixes
("attacking_heading_accuracy") and height already in centimetres. Rather than
assume either layout, we resolve each canonical name against a list of candidates
and report exactly what was found. That way the notebook runs on whichever file
you actually downloaded, and any genuinely missing attribute is reported loudly
instead of failing three cells later.
"""
from pathlib import Path
import re
import numpy as np
import pandas as pd

from src import config

# canonical name -> candidate source columns, most specific first
COLUMN_CANDIDATES = {
    "PlayerId":       ["sofifa_id", "player_id", "ID"],
    "Name":           ["short_name", "Name", "long_name"],
    "LongName":       ["long_name", "Name"],
    "Age":            ["age", "Age"],
    "Nationality":    ["nationality_name", "nationality", "Nationality"],
    "Club":           ["club_name", "club", "Club"],
    "Overall":        ["overall", "Overall"],
    "Potential":      ["potential", "Potential"],
    "ValueEur":       ["value_eur", "Value"],
    "WageEur":        ["wage_eur", "Wage"],
    "HeightRaw":      ["height_cm", "Height"],
    "WeightRaw":      ["weight_kg", "Weight"],
    "PreferredFoot":  ["preferred_foot", "PreferredFoot", "Preferred Foot"],
    "WeakFoot":       ["weak_foot", "WeakFoot", "Weak Foot"],
    "SkillMoves":     ["skill_moves", "SkillMoves", "Skill Moves"],
    "WorkRate":       ["work_rate", "WorkRate", "Work Rate"],
    "IntReputation":  ["international_reputation", "InternationalReputation"],
    "PlayerPositions": ["player_positions", "Position", "Positions"],
    "TeamPosition":   ["team_position", "TeamPosition"],
    # --- the 29 skill attributes named in the brief ---
    "Crossing":        ["attacking_crossing", "Crossing"],
    "Finishing":       ["attacking_finishing", "Finishing"],
    "HeadingAccuracy": ["attacking_heading_accuracy", "HeadingAccuracy", "Heading Accuracy"],
    "ShortPassing":    ["attacking_short_passing", "ShortPassing", "Short Passing"],
    "Volleys":         ["attacking_volleys", "Volleys"],
    "Dribbling":       ["skill_dribbling", "Dribbling"],
    "Curve":           ["skill_curve", "Curve"],
    "FKAccuracy":      ["skill_fk_accuracy", "FKAccuracy", "FK Accuracy"],
    "LongPassing":     ["skill_long_passing", "LongPassing", "Long Passing"],
    "BallControl":     ["skill_ball_control", "BallControl", "Ball Control"],
    "Acceleration":    ["movement_acceleration", "Acceleration"],
    "SprintSpeed":     ["movement_sprint_speed", "SprintSpeed", "Sprint Speed"],
    "Agility":         ["movement_agility", "Agility"],
    "Reactions":       ["movement_reactions", "Reactions"],
    "Balance":         ["movement_balance", "Balance"],
    "ShotPower":       ["power_shot_power", "ShotPower", "Shot Power"],
    "Jumping":         ["power_jumping", "Jumping"],
    "Stamina":         ["power_stamina", "Stamina"],
    "Strength":        ["power_strength", "Strength"],
    "LongShots":       ["power_long_shots", "LongShots", "Long Shots"],
    "Aggression":      ["mentality_aggression", "Aggression"],
    "Interceptions":   ["mentality_interceptions", "Interceptions"],
    "Positioning":     ["mentality_positioning", "Positioning"],
    "Vision":          ["mentality_vision", "Vision"],
    "Penalties":       ["mentality_penalties", "Penalties"],
    "Composure":       ["mentality_composure", "Composure"],
    "Marking":         ["defending_marking", "defending_marking_awareness", "Marking"],
    "StandingTackle":  ["defending_standing_tackle", "StandingTackle", "Standing Tackle"],
    "SlidingTackle":   ["defending_sliding_tackle", "SlidingTackle", "Sliding Tackle"],
    # goalkeeping, used only to identify keepers
    "GKDiving":        ["goalkeeping_diving", "GKDiving", "GK Diving"],
    "GKReflexes":      ["goalkeeping_reflexes", "GKReflexes", "GK Reflexes"],
}

# positional skill columns arrive lowercase in players_20.csv
for _pos in config.POSITION_SKILLS:
    COLUMN_CANDIDATES[_pos] = [_pos.lower(), _pos]


def find_data_files(data_dir=None):
    """Locate players_*.csv. Returns {version: path} sorted by version."""
    data_dir = Path(data_dir or config.DATA_DIR)
    found = {}
    for p in sorted(data_dir.rglob("*.csv")):
        m = re.search(r"players_(\d{2})", p.name.lower())
        if m:
            found[2000 + int(m.group(1))] = p
        elif "player" in p.name.lower():
            found.setdefault(0, p)
    if not found:
        raise FileNotFoundError(
            f"No players_*.csv under {data_dir}. Extract the zip so the CSV files "
            f"sit directly inside dataset/.")
    return dict(sorted(found.items()))


def resolve_schema(columns):
    """Map canonical names onto the columns actually present in the file."""
    cols = list(columns)
    lower = {c.lower(): c for c in cols}
    mapping, missing = {}, []
    for canon, candidates in COLUMN_CANDIDATES.items():
        for cand in candidates:
            if cand in cols:
                mapping[cand] = canon
                break
            if cand.lower() in lower:
                mapping[lower[cand.lower()]] = canon
                break
        else:
            missing.append(canon)
    return mapping, missing


def parse_positional_rating(series):
    """Turn '88+2' / '88-1' / '88' into a number.

    players_20.csv stores positional ratings as arithmetic strings: a base rating
    plus a chemistry//form modifier. Left as strings they are silently dropped by
    every numeric operation; naively cast with astype(int) they raise. Neither
    failure is obvious from a describe() call, which is why this gets its own
    tested function.
    """
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")
    s = series.astype("string").str.replace(" ", "", regex=False)
    base = pd.to_numeric(s.str.extract(r"^(-?\d+)", expand=False), errors="coerce")
    mod = pd.to_numeric(s.str.extract(r"^-?\d+([+-]\d+)$", expand=False), errors="coerce")
    # NOT base.add(..., fill_value=0): that turns a MISSING rating into 0, which
    # looks like a real value and quietly drags every positional mean down.
    # Plain addition keeps NaN as NaN.
    return base + mod.fillna(0)


def load_players(path=None, version=None, data_dir=None):
    """Load one CSV and return (dataframe with canonical names, schema report)."""
    if path is None:
        files = find_data_files(data_dir)
        version = version or max(files)
        path = files[version]
    raw = pd.read_csv(path, low_memory=False)
    mapping, missing = resolve_schema(raw.columns)

    df = raw.rename(columns=mapping)
    df = df[[c for c in df.columns if c in COLUMN_CANDIDATES]].copy()
    df = df.loc[:, ~df.columns.duplicated()]

    for pos in config.POSITION_SKILLS:
        if pos in df.columns:
            df[pos] = parse_positional_rating(df[pos])

    if version:
        df["FifaVersion"] = version

    report = {"file": str(path), "rows": len(raw), "source_columns": raw.shape[1],
              "mapped": len(mapping), "missing_canonical": missing,
              "version": version}
    return df, report


def load_all_versions(data_dir=None):
    """Stack every players_*.csv found, adding a FifaVersion column.

    WHY THIS IS WORTH DOING: the brief asks at what age players stop improving.
    Answering that from one season is confounded by survivorship -- weak
    thirty-somethings are simply not in the game, so average Overall rises with
    age for reasons that have nothing to do with development. Multiple versions
    let you track the SAME player ageing, which is the honest measurement.
    """
    files = find_data_files(data_dir)
    frames, reports = [], []
    for ver, path in files.items():
        d, rep = load_players(path=path, version=ver)
        frames.append(d); reports.append(rep)
    return pd.concat(frames, ignore_index=True), pd.DataFrame(reports)
