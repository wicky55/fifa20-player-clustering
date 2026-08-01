"""Saving and loading the fitted artifacts, so the app never re-fits."""
import json
import joblib
import numpy as np
import pandas as pd

from src import config

BUNDLE = config.MODELS_DIR / "cluster_bundle.joblib"
META = config.MODELS_DIR / "cluster_meta.json"


def save_bundle(preprocessor, model, feature_cols, Z, players, labels,
                cluster_names=None, extra=None):
    """Persist everything inference needs, in one file.

    Saving the preprocessor alongside the model is not optional. A StandardScaler
    holds the training means and variances; refitting it at serving time on
    different data shifts every value and silently changes predictions. The
    feature ORDER is saved for the same reason -- a column-order mismatch produces
    plausible nonsense rather than an error.
    """
    joblib.dump({"preprocessor": preprocessor, "model": model,
                 "feature_cols": list(feature_cols),
                 "Z": np.asarray(Z, dtype="float32"),
                 "labels": np.asarray(labels),
                 "players": players.reset_index(drop=True)}, BUNDLE, compress=3)
    META.write_text(json.dumps({
        "n_players": int(len(players)),
        "n_features": len(feature_cols),
        "n_clusters": int(len(set(np.asarray(labels)))),
        "feature_cols": list(feature_cols),
        "cluster_names": cluster_names or {},
        **(extra or {})}, indent=2), encoding="utf-8")
    return BUNDLE, META


def load_bundle():
    if not BUNDLE.exists():
        raise FileNotFoundError(
            f"{BUNDLE.name} not found. Run the notebook through the 'save artifacts' "
            f"cell before starting the app.")
    b = joblib.load(BUNDLE)
    b["meta"] = json.loads(META.read_text()) if META.exists() else {}
    return b


def similar_players(bundle, query, n=8):
    """Nearest neighbours in the fitted style space.

    Distance is computed in the same PCA space the clustering used, so 'similar'
    means similar skill profile -- not similar rating. A 65-rated player can be
    the nearest neighbour of an 88-rated one if they play the same way.
    """
    players, Z, labels = bundle["players"], bundle["Z"], bundle["labels"]
    name_col = "Name" if "Name" in players.columns else players.columns[0]
    hits = players.index[players[name_col].astype(str)
                         .str.contains(str(query), case=False, na=False)]
    if len(hits) == 0:
        return None, None
    i = int(hits[0])
    d = np.linalg.norm(Z - Z[i], axis=1)
    order = np.argsort(d)[1:n + 1]
    cols = [c for c in (name_col, "Age", "Club", "Nationality", "Overall",
                        "PrimaryPosition", "WageEur") if c in players.columns]
    out = players.loc[order, cols].copy()
    out["Distance"] = d[order].round(3)
    out["Cluster"] = labels[order]
    return players.loc[i, cols + []].to_dict() | {"Cluster": int(labels[i])}, out
