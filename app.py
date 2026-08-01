"""FIFA 20 Player Style Explorer — built on saved clustering artefacts.

Demonstrates that the model was saved properly rather than living only
in kernel memory, and lets anyone explore player similarity via the browser.
"""
import json, logging
from pathlib import Path
from flask import Flask, render_template, request, jsonify

from src import config
from src.persist import load_bundle, similar_players

app = Flask(__name__)
app.config["SECRET_KEY"] = "change-me-in-production"

logging.basicConfig(level=logging.INFO,
                    handlers=[logging.FileHandler(config.LOGS_DIR / "app.log"),
                              logging.StreamHandler()])
log = logging.getLogger("fifa")

_BUNDLE = None


def bundle():
    """Load once, on first request."""
    global _BUNDLE
    if _BUNDLE is None:
        _BUNDLE = load_bundle()
        log.info("loaded bundle: %d players, %d clusters",
                 len(_BUNDLE["players"]), len(set(_BUNDLE["labels"])))
    return _BUNDLE


# ── pages ────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    try:
        b = bundle()
        names = b["meta"].get("cluster_names", {})
        # build cluster summary stats
        import pandas as pd
        labels = b["labels"]
        players = b["players"]
        cluster_counts = {}
        for cid in sorted(set(labels), key=int):
            cluster_counts[str(cid)] = int((labels == int(cid)).sum()) if hasattr(labels, '__eq__') else 0
        return render_template("index.html", meta=b["meta"], cluster_names=names,
                               cluster_counts=cluster_counts, error=None)
    except FileNotFoundError as exc:
        return render_template("index.html", meta={}, cluster_names={},
                               cluster_counts={}, error=str(exc))


@app.route("/similar")
def similar():
    q = (request.args.get("player") or "").strip()
    if not q:
        return render_template("index.html", meta=bundle()["meta"],
                               cluster_names=bundle()["meta"].get("cluster_names", {}),
                               cluster_counts={},
                               error="Type a player name to search.")
    try:
        target, table = similar_players(bundle(), q, n=10)
    except FileNotFoundError as exc:
        return render_template("index.html", meta={}, cluster_names={},
                               cluster_counts={}, error=str(exc))
    if target is None:
        return render_template("index.html", meta=bundle()["meta"],
                               cluster_names=bundle()["meta"].get("cluster_names", {}),
                               cluster_counts={},
                               error=f"No player matching '{q}'.")
    names = bundle()["meta"].get("cluster_names", {})

    # ── build skill data for charts ──────────────────────────────
    import numpy as np

    def to_native(val):
        """Convert numpy scalars to plain Python so tojson won't choke."""
        if isinstance(val, (np.integer,)):
            return int(val)
        if isinstance(val, (np.floating,)):
            return 0 if np.isnan(val) else float(val)
        if isinstance(val, np.ndarray):
            return val.tolist()
        return val

    b = bundle()
    features = list(b["meta"].get("features", []))
    players_df = b["players"]

    # skill profile for target player
    target_skills = {}
    if features:
        row = players_df[players_df["Name"].str.contains(q, case=False, na=False)]
        if not row.empty:
            row = row.iloc[0]
            for f in features:
                if f in row.index:
                    target_skills[f] = to_native(row[f])

    # skill profiles for similar players
    similar_skills = []
    rows_list = table.to_dict("records")
    # sanitise every value in rows_list too
    rows_list = [{k: to_native(v) for k, v in rec.items()} for rec in rows_list]

    for rec in rows_list:
        pname = rec.get("Name", "")
        match = players_df[players_df["Name"] == pname]
        if match.empty:
            match = players_df[players_df["Name"].str.contains(pname, case=False, na=False)]
        sk = {}
        if not match.empty and features:
            mrow = match.iloc[0]
            for f in features:
                if f in mrow.index:
                    sk[f] = to_native(mrow[f])
        similar_skills.append(sk)

    # sanitise target dict
    target = {k: to_native(v) for k, v in target.items()}

    # cluster distribution among similar players
    cluster_dist = {}
    for rec in rows_list:
        cid = str(rec.get("Cluster", "?"))
        cluster_dist[cid] = cluster_dist.get(cid, 0) + 1

    return render_template("similar.html", query=q, target=target,
                           rows=rows_list, columns=list(table.columns),
                           cluster_names=names,
                           features=features,
                           target_skills=target_skills,
                           similar_skills=similar_skills,
                           cluster_dist=cluster_dist)


@app.route("/analysis")
def analysis():
    """Serve notebook visualisations exported to static/img/."""
    manifest_path = Path(app.static_folder) / "img" / "manifest.json"
    plots = []
    tags = set()
    if manifest_path.exists():
        plots = json.loads(manifest_path.read_text())
        # auto-tag by keywords in caption
        for p in plots:
            cap = p.get("caption", "").lower()
            if any(w in cap for w in ("elbow", "silhouette", "inertia", "k-means", "cluster")):
                p["tag"] = "Clustering"
            elif any(w in cap for w in ("corr", "heatmap", "distribution", "hist", "box")):
                p["tag"] = "EDA"
            elif any(w in cap for w in ("pca", "tsne", "umap", "scatter", "2d", "3d")):
                p["tag"] = "Dimensionality"
            elif any(w in cap for w in ("radar", "profile", "feature")):
                p["tag"] = "Profiles"
            else:
                p["tag"] = "Other"
            tags.add(p["tag"])
    return render_template("analysis.html", plots=plots, tags=sorted(tags))


# ── API ──────────────────────────────────────────────────────────────────

@app.route("/api/similar")
def api_similar():
    q = (request.args.get("player") or "").strip()
    if not q:
        return jsonify(error="pass ?player=NAME"), 400
    try:
        target, table = similar_players(bundle(), q, n=int(request.args.get("n", 8)))
    except FileNotFoundError as exc:
        return jsonify(error=str(exc)), 503
    if target is None:
        return jsonify(error=f"no player matching '{q}'"), 404
    return jsonify(query=q, target=target, similar=table.to_dict("records"))


@app.route("/health")
def health():
    ok = (config.MODELS_DIR / "cluster_bundle.joblib").exists()
    return jsonify(status="ok" if ok else "bundle_missing",
                   loaded=_BUNDLE is not None), (200 if ok else 503)


if __name__ == "__main__":
    app.run(debug=True, port=5000)