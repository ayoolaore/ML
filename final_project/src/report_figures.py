"""Figures for the report and slides. Run from the project folder: python src/report_figures.py
Reads results/stage6/pairs.csv and runs/06_unseen_lighting_run.ipynb. Writes PNGs to results/figures/."""
import base64, io, json, shutil
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image
from sklearn.metrics import average_precision_score

OUT = Path("results/figures"); OUT.mkdir(parents=True, exist_ok=True)
INK, MUTED, GRID, BLUE = "#191919", "#666666", "#ececec", "#257de0"
SEEN = ["lighting", "combined"]
UNSEEN = ["spotlight", "low light", "tone", "reflection", "hard shadows", "unseen combined"]

def run_image(cell, n=0):
    """The n-th figure saved in a cell of the Stage 6 run."""
    outputs = json.loads(Path("runs/06_unseen_lighting_run.ipynb").read_text())["cells"][cell]["outputs"]
    images = [o["data"]["image/png"] for o in outputs if "image/png" in o.get("data", {})]
    return Image.open(io.BytesIO(base64.b64decode(images[n]))).convert("RGB")

def clean_axes(ax, grid):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.grid(axis=grid, color=GRID); ax.set_axisbelow(True); ax.tick_params(length=0, colors=MUTED)

# Figure 1: one crop under every condition, cut out of the Stage 6 figure (its first row) and laid out as a 3 x 3 grid
strip = run_image(7, 0)
names = ["clean", "lighting", "combined", "tone", "spotlight", "hard shadows", "reflection", "low light", "unseen combined"]
lefts = [10, 238, 467, 695, 923, 1152, 1380, 1608, 1837]
fig, axes = plt.subplots(3, 3, figsize=(6.5, 7.1))
for ax, name, x in zip(axes.flat, names, lefts):
    ax.imshow(strip.crop((x + 1, 54, x + 213, 266))); ax.axis("off")
    ax.set_title(name if name == "clean" else f"{name} ({'in training' if name in SEEN else 'unseen'})".replace("unseen combined (unseen)", "combined (unseen)"), fontsize=10, color=INK)
fig.tight_layout(); fig.savefig(OUT / "fig1_conditions.png", dpi=200); plt.close(fig)

# Figure 2: search accuracy by crop size, released SSCD (recall@1, clean queries, from the Stage 3 run)
crops = ["100%", "75%", "50%", "25%", "10%", "5%", "2%", "1%"]
search = [("30 regions, 640 px original", [1, 1, 1, 1, .998, .959, .563, .106], "#0f4c97", "o"),
          ("30 regions, 320 px original", [1, 1, 1, .999, .976, .744, .138, .016], "#4f97e6", "s"),
          ("1 descriptor, 320 px original", [1, 1, 1, .996, .901, .492, .101, .019], "#8a8a8a", "^")]
fig, ax = plt.subplots(figsize=(6.5, 3.7))
for name, values, color, marker in search:
    ax.plot(range(8), [100 * v for v in values], color=color, marker=marker, ms=7, mec="white", mew=1.2, lw=2, label=name)
    left = values[5] < 0.5                                     # the lowest label goes below its line, clear of the others
    ax.annotate(f"{100 * values[5]:.0f}%", (5, 100 * values[5]), xytext=(-8, -9) if left else (8, -5 if values[5] < 0.9 else 0), textcoords="offset points",
                ha="right" if left else "left", fontsize=9, color=INK)
ax.set_xticks(range(8)); ax.set_xticklabels(crops); ax.set_ylim(0, 105); ax.set_yticks(range(0, 101, 25)); ax.set_yticklabels([f"{t}%" for t in range(0, 101, 25)])
ax.set_xlabel("crop size (share of the artwork)", color=MUTED); ax.set_title("right artwork ranked first", loc="left", fontsize=10, color=INK)
clean_axes(ax, "y"); ax.legend(frameon=False, fontsize=9, loc="lower left")
fig.tight_layout(); fig.savefig(OUT / "fig2_crop_size.png", dpi=200); plt.close(fig)

# Figure 3: average precision on 5% crops before and after training
pairs = pd.read_csv("results/stage6/pairs.csv"); pairs = pairs[pairs.frac == 0.05]
ap = {c: [average_precision_score(g.label, g[m]) for m in ("SSCD local, multi-scale", "trained: local, multi-scale")] for c, g in pairs.groupby("condition")}
rows = SEEN + UNSEEN
print("Figure 3 values (released, trained):"); [print(f"  {c:16s} {ap[c][0]:.3f} {ap[c][1]:.3f}") for c in rows]
fig, ax = plt.subplots(figsize=(6.5, 4.1))
pos = [i + (0.5 if c in UNSEEN else 0) for i, c in enumerate(rows)]
for y, c in zip(pos, rows):
    a, b = ap[c]
    ax.plot([a, b], [y, y], color="#c9d8ea", lw=4, solid_capstyle="round", zorder=1)
    ax.scatter(a, y, s=60, facecolor="white", edgecolor=MUTED, linewidth=1.8, zorder=3); ax.scatter(b, y, s=70, color=BLUE, edgecolor="white", linewidth=1, zorder=4)
    ax.text(1.045, y, f"{a:.3f}", va="center", ha="center", fontsize=9, color=MUTED); ax.text(1.135, y, f"{b:.3f}", va="center", ha="center", fontsize=9, color=INK)
ax.scatter([], [], s=60, facecolor="white", edgecolor=MUTED, linewidth=1.8, label="released SSCD"); ax.scatter([], [], s=70, color=BLUE, label="after training")
ax.axhline(1.75, color="#bfbfbf", lw=1); ax.text(1.045, -0.75, "released", ha="center", fontsize=8.5, color=MUTED); ax.text(1.135, -0.75, "trained", ha="center", fontsize=8.5, color=INK)
ax.set_yticks(pos); ax.set_yticklabels([f"{c} (in training)" if c in SEEN else c if "unseen" in c else f"{c} (unseen)" for c in rows], color=INK)
ax.set_ylim(8.1, -1.1); ax.set_xlim(0.4, 1.18); ax.set_xticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]); ax.set_xlabel("average precision, 5% crops", color=MUTED)
clean_axes(ax, "x"); ax.tick_params(axis="y", labelcolor=INK)
ax.legend(frameon=False, fontsize=9, ncol=2, loc="lower left", bbox_to_anchor=(0, 0.99), borderaxespad=0)
fig.tight_layout(); fig.savefig(OUT / "fig3_training_gain.png", dpi=200); plt.close(fig)

# Figure 4 is Stage 7's own figure; Figure 5 is from the Stage 6 run
shutil.copy("results/stage7/combining.png", OUT / "fig4_combining.png")
run_image(26, 0).save(OUT / "fig5_hard_shadows.png")

# The two-page report's single figure: average precision on 5% crops for SIFT, the trained model and the either rule (Stage 7)
ap7 = pd.read_csv("results/stage7/ap.csv"); ap7 = ap7[ap7.frac == 0.05].set_index(["method", "condition"]).AP
shown = [("SIFT", "SIFT", "#f47230", "s"), ("trained", "trained model", BLUE, "o"), ("either: SIFT, trained", "either one", "#00b894", "D")]
rows = ["clean"] + SEEN + UNSEEN
pos = [i + (0.4 if c in UNSEEN else 0) for i, c in enumerate(rows)]
fig, ax = plt.subplots(figsize=(6.5, 3.0))
for y in pos:
    ax.axhspan(y - 0.42, y + 0.42, color="#f7f7f7", zorder=0)
for shift, (m, name, color, marker) in zip((-0.22, 0, 0.22), shown):
    ax.scatter([ap7[m, c] for c in rows], [y + shift for y in pos], s=30, color=color, marker=marker, edgecolor="white", linewidth=0.8, label=name, zorder=3)
for y, c in zip(pos, rows):
    ax.text(1.035, y, f"{ap7['either: SIFT, trained', c]:.2f}", va="center", ha="center", fontsize=8, color=INK)
ax.set_yticks(pos); ax.set_yticklabels([c if c == "clean" or "unseen" in c else f"{c} ({'in training' if c in SEEN else 'unseen'})" for c in rows])
ax.set_ylim(pos[-1] + 0.55, -0.6); ax.set_xlim(0.5, 1.065); ax.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
ax.set_xlabel("average precision on 5% crops (number at right: either one)", fontsize=8.5, color=MUTED)
clean_axes(ax, "x"); ax.tick_params(labelsize=8.5); ax.tick_params(axis="y", labelcolor=INK)
ax.legend(frameon=False, fontsize=8.5, ncol=3, loc="lower left", bbox_to_anchor=(0, 0.99), borderaxespad=0, handletextpad=0.2)
fig.tight_layout(pad=0.4); fig.savefig(OUT / "short_report_figure.png", dpi=250); plt.close(fig)
