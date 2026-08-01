"""Run this once to export every plot from your notebook as a PNG.

Usage:
    python export_plots.py

It re-executes each code cell of the notebook. Every matplotlib figure
that gets created is intercepted and saved to  static/img/plot_01.png,
plot_02.png, …  along with a manifest (static/img/manifest.json) that
maps each filename to the markdown/comment caption above the cell.

Prerequisites:
    pip install nbformat nbconvert matplotlib
"""

import json, re, sys
from pathlib import Path

import nbformat
from nbconvert.preprocessors import ExecutePreprocessor
import matplotlib
matplotlib.use("Agg")                       # headless backend
import matplotlib.pyplot as plt

# ── paths ────────────────────────────────────────────────────────
NB_DIR    = Path("notebooks")
IMG_DIR   = Path("static/img")
IMG_DIR.mkdir(parents=True, exist_ok=True)

# find the first .ipynb in notebooks/
notebooks = sorted(NB_DIR.glob("*.ipynb"))
if not notebooks:
    sys.exit("No notebook found in notebooks/")
nb_path = notebooks[0]
print(f"Reading {nb_path}")

# ── read & execute ───────────────────────────────────────────────
nb = nbformat.read(nb_path, as_version=4)
ep = ExecutePreprocessor(timeout=300, kernel_name="python3")
ep.preprocess(nb, {"metadata": {"path": str(nb_path.parent)}})

# ── walk cells, find figures ─────────────────────────────────────
manifest = []
plot_idx  = 0

for i, cell in enumerate(nb.cells):
    # look for image/png outputs
    if cell.cell_type != "code":
        continue
    for out in cell.get("outputs", []):
        png_data = None
        if out.output_type == "display_data":
            png_data = out.data.get("image/png")
        elif out.output_type == "execute_result":
            png_data = out.data.get("image/png")

        if not png_data:
            continue

        plot_idx += 1
        fname = f"plot_{plot_idx:02d}.png"
        fpath = IMG_DIR / fname

        import base64
        fpath.write_bytes(base64.b64decode(png_data))

        # try to grab a caption from the preceding markdown cell
        caption = ""
        if i > 0 and nb.cells[i - 1].cell_type == "markdown":
            md = nb.cells[i - 1].source.strip().split("\n")
            # use first heading or first line
            for line in md:
                cleaned = re.sub(r"^#+\s*", "", line).strip()
                if cleaned:
                    caption = cleaned
                    break
        if not caption:
            # fallback: first comment line in the code cell
            for line in cell.source.split("\n"):
                if line.strip().startswith("#"):
                    caption = line.strip().lstrip("#").strip()
                    break

        manifest.append({"file": fname, "caption": caption or f"Figure {plot_idx}"})
        print(f"  saved {fname}  –  {caption or '(no caption)'}")

# ── write manifest ───────────────────────────────────────────────
manifest_path = IMG_DIR / "manifest.json"
manifest_path.write_text(json.dumps(manifest, indent=2))
print(f"\nDone: {plot_idx} plots → {IMG_DIR}/")
print(f"Manifest → {manifest_path}")