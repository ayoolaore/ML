# %% [markdown]
# # Stage 7: combining the trained model with SIFT
#
# Stage 6 left two methods with opposite strengths. The trained local descriptors win on small crops under smooth lighting.
# SIFT wins under sharp-edged shadows, where every SSCD-based score collapses.
# This notebook asks whether one decision rule that uses both keeps both strengths.
#
# Nothing is trained on images and no GPU is needed. The input is Stage 6's `pairs.csv`, which holds every method's score for all 94,095 pairs.
#
# Two ways of combining are compared. Both were chosen after Stage 6's results, but before any combined result was computed:
#
# | rule | how it decides | what is fitted |
# |---|---|---|
# | **fused** | a logistic regression on the model's score and log(1 + SIFT matches) | two weights and an intercept |
# | **either** | accept if SIFT clears its own threshold **or** the model clears its own | one threshold per method |
#
# Three rules keep the test fair:
#
# 1. **Different artworks.** Everything is fitted on half of the source artworks and measured on the other half, then the halves swap. Numbers are the mean of the two halves.
# 2. **Seen conditions only.** Fitting uses clean, lighting and combined. The unseen effects stay unseen.
# 3. **One rule for all conditions.** A real system does not know what kind of light a photograph was taken in.
#
# **To run:** put `pairs.csv` next to this notebook or in `results/stage6/`, or attach it on Kaggle. It takes well under a minute on a laptop.

# %%
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PAIRS_FILE = None          # path to Stage 6's pairs.csv; None = look for it
BOOTSTRAP = 500            # resamples of the source artworks for the confidence intervals
SEED = 0
FPR = 0.01                 # false positives allowed on the fitting half

if PAIRS_FILE is None:
    places = [Path("pairs.csv"), Path("results/stage6/pairs.csv"), Path("../results/stage6/pairs.csv"), Path("/kaggle/working/stage6/pairs.csv")]
    if Path("/kaggle/input").exists():
        places += sorted(Path("/kaggle/input").rglob("pairs.csv"))
    PAIRS_FILE = next((p for p in places if p.exists()), None)
assert PAIRS_FILE is not None, "pairs.csv not found: put it next to this notebook, or set PAIRS_FILE"
WORK_DIR = Path("/kaggle/working/stage7") if Path("/kaggle/working").exists() else Path("results/stage7")
WORK_DIR.mkdir(parents=True, exist_ok=True)

SEEN = ["clean", "lighting", "combined"]
UNSEEN = ["tone", "spotlight", "hard shadows", "reflection", "low light", "unseen combined"]
CONDITIONS = SEEN + UNSEEN
POOLS = {"clean + seen": SEEN, "clean + unseen": ["clean"] + UNSEEN}

SIFT, TRAINED, RELEASED = "SIFT", "trained: local, multi-scale", "SSCD local, multi-scale"
pairs = pd.read_csv(PAIRS_FILE)
FRACTIONS = sorted(pairs.frac.unique(), reverse=True)
label = pairs.label.to_numpy()
group = pairs.group.to_numpy()                                   # the source artwork each query was cut from
half = group % 2                                                 # the two halves of the artworks
seen = pairs.condition.isin(SEEN).to_numpy()
print(f"{PAIRS_FILE}: {len(pairs):,} pairs ({label.sum():,} true) from {len(np.unique(group))} source artworks")
for h in (0, 1):
    print(f"  half {h}: {len(np.unique(group[half == h]))} artworks, {label[half == h].sum():,} true and {(label[half == h] == 0).sum():,} false pairs")

# %% [markdown]
# **Check.** Recomputed over all artworks, the single methods must give Stage 6's pooled numbers.

# %%
def threshold_at(score, label, fpr=FPR):
    """The score that a share `fpr` of the false pairs exceeds (same definition as Stages 4 to 6)."""
    negatives = np.sort(score[label == 0])[::-1]
    return negatives[min(len(negatives) - 1, int(fpr * len(negatives)))]

def recall_at_fpr(score, label, fpr=FPR):
    return float((score[label == 1] > threshold_at(score, label, fpr)).mean())

STAGE6 = {(SIFT, "clean + seen"): (0.902, 0.867), (SIFT, "clean + unseen"): (0.893, 0.857),
          (TRAINED, "clean + seen"): (0.987, 0.955), (TRAINED, "clean + unseen"): (0.890, 0.800),
          (RELEASED, "clean + seen"): (0.905, 0.736), (RELEASED, "clean + unseen"): (0.868, 0.744)}
worst = 0
for (method, pool), expected in STAGE6.items():
    sel = pairs.condition.isin(POOLS[pool]).to_numpy()
    s = pairs[method].to_numpy()[sel]
    got = average_precision_score(label[sel], s), recall_at_fpr(s, label[sel])
    worst = max(worst, *(abs(a - b) for a, b in zip(got, expected)))
print(f"largest difference from Stage 6's pooled numbers: {worst:.4f}", "(matches)" if worst <= 0.0006 else "(DOES NOT MATCH: is this Stage 6's file?)")

# %% [markdown]
# ## 1. Do the two methods fail on different pairs?
#
# Combining can only help if one method accepts true pairs that the other misses. Each method gets its own threshold,
# set at 1% false positives on the other half of the artworks. The table sorts the true pairs by who accepts them.

# %%
def accepts(method, fpr):
    """Which pairs a method accepts, with the threshold taken from the other half's artworks under the seen conditions."""
    s, out = pairs[method].to_numpy(), np.zeros(len(pairs), bool)
    for h in (0, 1):
        fit = (half != h) & seen
        out[half == h] = s[half == h] > threshold_at(s[fit], label[fit], fpr)
    return out

a, b, true = accepts(TRAINED, FPR), accepts(SIFT, FPR), label == 1
overlap = pd.DataFrame({c: {"both": (a & b)[t].mean(), "only trained": (a & ~b)[t].mean(), "only SIFT": (~a & b)[t].mean(), "neither": (~a & ~b)[t].mean()}
                        for c in CONDITIONS for t in [true & (pairs.condition == c).to_numpy()]}).T
print("share of true pairs accepted by\n" + overlap.round(3).to_string())

# %% [markdown]
# ## 2. The two rules
#
# The **either** rule is a yes or no decision, so it has no score of its own. To give it an average precision, each method's score is first turned into
# the share of false pairs in the fitting half that score at least as high. The pair then keeps the rarer of its two values. Moving one cut-off along this scale
# is the same as moving both thresholds together.
#
# Both rules are also built with the **released** SSCD model in place of the trained one. That control shows what the training still adds once SIFT is there.

# %%
def fused(method):
    X, out = np.c_[pairs[method], np.log1p(pairs[SIFT])], np.zeros(len(pairs))
    for h in (0, 1):
        fit = (half != h) & seen
        model = make_pipeline(StandardScaler(), LogisticRegression()).fit(X[fit], label[fit])
        out[half == h] = model.decision_function(X[half == h])
    return out

def rarity(reference, s):
    """-log10 of the share of reference false pairs that score at least s."""
    r = np.sort(reference)
    return -np.log10((1 + len(r) - np.searchsorted(r, s, side="left")) / (len(r) + 1))

def either(method):
    out = np.zeros(len(pairs))
    for h in (0, 1):
        fit, use = (half != h) & seen & (label == 0), half == h
        out[use] = np.max([rarity(pairs[m].to_numpy()[fit], pairs[m].to_numpy()[use]) for m in (SIFT, method)], axis=0)
    return out

scores = {"SIFT": pairs[SIFT].to_numpy(), "released": pairs[RELEASED].to_numpy(), "trained": pairs[TRAINED].to_numpy(),
          "fused: SIFT, released": fused(RELEASED), "fused: SIFT, trained": fused(TRAINED),
          "either: SIFT, released": either(RELEASED), "either: SIFT, trained": either(TRAINED)}

def by_half(metric, score, sel):
    """The metric on each half of the artworks, averaged."""
    return np.mean([metric(score[sel & (half == h)], label[sel & (half == h)]) for h in (0, 1)])

ap = lambda s, l: average_precision_score(l, s)

# %% [markdown]
# ## 3. Results
#
# The single methods are measured on the same halves, so their numbers can differ from Stage 6 in the third decimal.

# %%
pooled = pd.DataFrame({m: {f"{name}, {pool}": by_half(f, s, pairs.condition.isin(cs).to_numpy())
                           for name, f in [("AP", ap), ("recall at 1% FP", recall_at_fpr)] for pool, cs in POOLS.items()} for m, s in scores.items()}).T
cell = {(m, c, frac): by_half(ap, s, ((pairs.condition == c) & (pairs.frac == frac)).to_numpy()) for m, s in scores.items() for c in CONDITIONS for frac in FRACTIONS}
cell = pd.Series(cell).rename_axis(["method", "condition", "frac"])
mean_ap = cell.groupby(["method", "condition"]).mean().unstack()[CONDITIONS].loc[list(scores)]
print("one threshold for a set of conditions and all crop sizes\n" + pooled.round(3).to_string() + "\n")
print("average precision, averaged over crop sizes\n" + mean_ap.round(3).to_string() + "\n")
for frac in (0.10, 0.05):
    print(f"average precision at {frac:.0%} crops\n" + cell.xs(frac, level="frac").unstack()[CONDITIONS].loc[list(scores)].round(3).to_string() + "\n")
pooled.to_csv(WORK_DIR / "pooled.csv"); cell.rename("AP").to_csv(WORK_DIR / "ap.csv")

# %% [markdown]
# **With the thresholds fixed in advance.** The tables above read each threshold off the test half's own false pairs. A real system has to set it beforehand.
# Here the thresholds come from the fitting half only: 1% for a method on its own, and 0.5% for each of the two in the either rule, so that together they stay near 1%.
# The false-positive rate is now a result, not a setting.

# %%
def accepts_score(score, fpr=FPR):
    out = np.zeros(len(pairs), bool)
    for h in (0, 1):
        fit = (half != h) & seen
        out[half == h] = score[half == h] > threshold_at(score[fit], label[fit], fpr)
    return out

decisions = {"SIFT": accepts(SIFT, FPR), "trained": accepts(TRAINED, FPR), "fused: SIFT, trained": accepts_score(scores["fused: SIFT, trained"]),
             "either: SIFT, released": accepts(SIFT, FPR / 2) | accepts(RELEASED, FPR / 2),
             "either: SIFT, trained": accepts(SIFT, FPR / 2) | accepts(TRAINED, FPR / 2)}
groups = {**{c: [c] for c in CONDITIONS}, **POOLS}
recall = pd.DataFrame({m: {g: d[true & pairs.condition.isin(cs).to_numpy()].mean() for g, cs in groups.items()} for m, d in decisions.items()}).T
false_rate = pd.DataFrame({m: {g: d[~true & pairs.condition.isin(cs).to_numpy()].mean() for g, cs in groups.items()} for m, d in decisions.items()}).T
print("true pairs accepted\n" + recall.round(3).to_string() + "\n")
print("false pairs accepted (the aim is 0.010)\n" + false_rate.round(4).to_string())
recall.to_csv(WORK_DIR / "fixed_threshold_recall.csv"); false_rate.to_csv(WORK_DIR / "fixed_threshold_false_positives.csv")

# %% [markdown]
# **How certain are the differences?** The 45 queries cut from one artwork are not independent, so whole artworks are resampled.
# Each row is a difference in recall at 1% false positives, with its 95% interval. An interval that contains 0 means the test cannot tell the two apart.
# The fitted weights are kept fixed, so the intervals cover the choice of test artworks and not the fitting.

# %%
rng = np.random.default_rng(SEED)
rows_of = {g: np.flatnonzero(group == g) for g in np.unique(group)}
inside = np.unique(group[pairs.in_collection.to_numpy()])
outside = np.setdiff1d(np.unique(group), inside)
compare = [("either: SIFT, trained", "SIFT"), ("either: SIFT, trained", "trained"), ("either: SIFT, trained", "fused: SIFT, trained"), ("either: SIFT, trained", "either: SIFT, released")]
used = sorted({m for pair in compare for m in pair})
in_pool = {pool: pairs.condition.isin(cs).to_numpy() for pool, cs in POOLS.items()}
draws = []
for _ in range(BOOTSTRAP):
    rows = np.concatenate([rows_of[g] for g in np.r_[rng.choice(inside, len(inside)), rng.choice(outside, len(outside))]])
    draw = {}
    for pool, keep in in_pool.items():
        halves = [rows[keep[rows] & (half[rows] == h)] for h in (0, 1)]
        for m in used:
            draw[pool, m] = np.mean([recall_at_fpr(scores[m][r], label[r]) for r in halves])
    draws.append(draw)
draws = pd.DataFrame(draws)
table = []
for pool in POOLS:
    for m, n in compare:
        low, high = np.percentile(draws[(pool, m)] - draws[(pool, n)], [2.5, 97.5])
        table.append({"conditions": pool, "comparison": f"{m}  minus  {n}", "difference": pooled.loc[m, f"recall at 1% FP, {pool}"] - pooled.loc[n, f"recall at 1% FP, {pool}"], "from": low, "to": high})
table = pd.DataFrame(table)
print(table.round(3).to_string(index=False))
table.to_csv(WORK_DIR / "differences.csv", index=False)

# %% [markdown]
# **How often is SIFT needed?** With the either rule, a pair the trained model accepts needs no SIFT: the answer is already yes.

# %%
skip = accepts(TRAINED, FPR / 2)
print(f"pairs settled by the trained model alone: {skip[true].mean():.1%} of true pairs, {skip[~true].mean():.1%} of false pairs")

# %%
shown = {"SIFT": ("SIFT", "#f47230", "s"), "trained": ("trained model", "#257de0", "o"), "either: SIFT, trained": ("either rule (both)", "#00b894", "D")}
INK, MUTED = "#191919", "#666666"
fig, axes = plt.subplots(1, 2, figsize=(11, 5.6), sharey=True)
y = np.arange(len(CONDITIONS))
panels = [("averaged over crop sizes", mean_ap), ("5% crops only", cell.xs(0.05, level="frac").unstack()[CONDITIONS])]
for ax, (title, data) in zip(axes, panels):
    for i, c in enumerate(CONDITIONS):
        values = data.loc[list(shown), c]
        ax.axhspan(i - 0.36, i + 0.36, color="#f7f7f7", zorder=0)
        ax.text(1.025, i, f"{values['either: SIFT, trained']:.3f}", va="center", fontsize=9, color=INK)
    for shift, (m, (name, color, marker)) in zip((-0.2, 0, 0.2), shown.items()):      # one line each, so equal values stay visible
        ax.scatter(data.loc[m, CONDITIONS], y + shift, s=55, color=color, marker=marker, edgecolor="white", linewidth=1.5, label=name, zorder=3)
    ax.axhline(len(SEEN) - 0.5, color="#bfbfbf", lw=1)
    ax.set_xlim(0.5, 1.11); ax.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0]); ax.set_title(title, fontsize=11, color=INK, loc="left")
    ax.set_xlabel("average precision (number at right: either rule)", fontsize=9, color=MUTED); ax.grid(axis="x", color="#ececec"); ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False); ax.tick_params(length=0, colors=MUTED)
axes[0].set_yticks(y); axes[0].set_yticklabels([c if c in ("clean", "unseen combined") else f"{c} ({'seen' if c in SEEN else 'unseen'})" for c in CONDITIONS], color=INK)
axes[0].invert_yaxis()
fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False, fontsize=10)
fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(WORK_DIR / "combining.png", dpi=180); plt.show()

# %% [markdown]
# ## 4. What this shows
#
# - **The either rule keeps both strengths.** With one threshold over clean and unseen conditions, it accepts 90% of true pairs at 1% false positives. SIFT alone accepts 85% and the trained model alone 80%. On clean and seen conditions it matches the trained model (95.7% against 95.6%).
# - **The fused score does not.** It is slightly better on seen conditions (96.4%), but under hard shadows it falls to an average precision of 0.729, below SIFT's 0.883. Its weights were learned where the trained model is reliable, so a low model score drags down a pair that SIFT has matched. The either rule lets no method veto the other.
# - **Training still matters, but mostly for the effects it covered.** With the released model in the trained model's place, the either rule drops from 95.7% to 89.8% on seen conditions, but only from 90.0% to 89.4% on unseen ones. On unseen light, most of the gain comes from SIFT.
# - **The thresholds carry over on average, not per condition.** Set in advance, they give 0.98% false positives on clean and unseen conditions together. Clean and low-light queries run higher (1.8% and 1.7%), the warped and blurred ones lower.
# - **SIFT can be skipped only after a yes.** The trained model settles 78% of true pairs alone. Almost every false pair still needs SIFT, so in a search with many look-alikes the saving is small.
#
# **Limits.** The idea of combining came from Stage 6's results on these same artworks, so a new set of artworks would be a stronger test. The two halves share no source artworks, but many of the same look-alike images appear in both.
# Small crops under hard shadows (0.703 at 5%) and under several unseen effects at once (0.691) are still unsolved. All distortions are synthetic. Location is not combined here.
