# %% [markdown]
# # Stage 1: crop benchmark and SSCD baseline
#
# **Question:** how does the accuracy of the pretrained SSCD descriptor fall as a query shows a smaller and smaller detail of an artwork?
#
# What this notebook does:
# 1. Splits the artwork images into reference images, held-out "no match" images and a training pool for later stages.
# 2. Cuts one random crop per artwork at each crop size (100% of the area down to 5%).
# 3. Computes SSCD descriptors for references and crops.
# 4. Matches each crop against the reference set and reports accuracy per crop size.
#
# **To run on Kaggle:** attach a WikiArt dataset (Add Input), turn on the GPU and turn on Internet (needed once to download the SSCD weights).
#
# Everything is cached under `WORK_DIR`. Delete that folder to start again from scratch.

# %%
import os, math, json, time
from pathlib import Path

ON_KAGGLE = Path("/kaggle/working").exists()
# SMOKE_TEST=1 runs a tiny synthetic dataset with a random stand-in model.
# It only checks that the code runs; its numbers mean nothing.
SMOKE_TEST = os.environ.get("SMOKE_TEST") == "1"

DATA_DIR = None            # folder of artwork images; None = everything under /kaggle/input
WORK_DIR = Path("/kaggle/working/stage1") if ON_KAGGLE else Path("work/stage1")

SEED = 82
N_QUERY_SOURCES = 1000     # reference artworks that crops are cut from
N_DISTRACTORS = 9000       # other reference artworks
N_NEGATIVE_SOURCES = 1000  # artworks left out of the reference set; their crops should match nothing
CROP_FRACTIONS = [1.0, 0.75, 0.50, 0.25, 0.10, 0.05]   # fraction of the image area
MIN_SHORT_SIDE = 800       # crop sources must be at least this many pixels on the short side

INPUT_SIZE = 320           # SSCD README's batch-friendly option: resize straight to 320x320
BATCH_SIZE = 128
NUM_WORKERS = 4
MODEL_NAME = "sscd_disc_mixup"
MODEL_URL = f"https://dl.fbaipublicfiles.com/sscd-copy-detection/{MODEL_NAME}.torchscript.pt"

DUP_SIM = 0.75             # reference images more similar than this are treated as the same artwork
COPY_THRESHOLD = 0.75      # SSCD README: pairs above 0.75 are copies with 90% precision on DISC
TOP_K = 10

if SMOKE_TEST:
    WORK_DIR = Path("work/smoke_stage1")
    N_QUERY_SOURCES, N_DISTRACTORS, N_NEGATIVE_SOURCES = 10, 30, 10
    MIN_SHORT_SIDE, INPUT_SIZE, BATCH_SIZE, NUM_WORKERS = 400, 96, 16, 0
    DUP_SIM = 0.9999

WORK_DIR.mkdir(parents=True, exist_ok=True)

# %%
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from concurrent.futures import ThreadPoolExecutor
from PIL import Image, ImageDraw
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

Image.MAX_IMAGE_PIXELS = 400_000_000   # some museum scans are very large
device = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", device, "| torch", torch.__version__)

# The cached files are only valid for the settings they were made with.
config = dict(seed=SEED, n_query=N_QUERY_SOURCES, n_distractors=N_DISTRACTORS,
              n_negative=N_NEGATIVE_SOURCES, fractions=CROP_FRACTIONS,
              min_short_side=MIN_SHORT_SIDE, input_size=INPUT_SIZE,
              model="stand-in" if SMOKE_TEST else MODEL_NAME)
config_path = WORK_DIR / "config.json"
if config_path.exists():
    saved = json.loads(config_path.read_text())
    assert saved == config, (
        f"Settings changed since the cache in {WORK_DIR} was made. "
        "Delete that folder (or change WORK_DIR) and run again.")
else:
    config_path.write_text(json.dumps(config, indent=2))

# %% [markdown]
# ## 1. Find the images

# %%
IMG_EXT = {".jpg", ".jpeg", ".png"}

def make_smoke_images(folder, n=70):
    """Synthetic 'paintings' (random shapes) so the code can be checked without a dataset."""
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    for i in range(n):
        path = folder / f"img_{i:03d}.jpg"
        if path.exists():
            continue
        w, h = int(rng.integers(500, 900)), int(rng.integers(500, 900))
        im = Image.new("RGB", (w, h), tuple(int(v) for v in rng.integers(0, 255, 3)))
        draw = ImageDraw.Draw(im)
        for _ in range(40):
            x0, y0 = int(rng.integers(0, w - 20)), int(rng.integers(0, h - 20))
            x1, y1 = x0 + int(rng.integers(10, w // 3)), y0 + int(rng.integers(10, h // 3))
            color = tuple(int(v) for v in rng.integers(0, 255, 3))
            (draw.ellipse if rng.random() < 0.5 else draw.rectangle)([x0, y0, x1, y1], fill=color)
        im.save(path, quality=92)
    return folder

if SMOKE_TEST:
    DATA_DIR = make_smoke_images(WORK_DIR / "smoke_images")
elif DATA_DIR is None:
    DATA_DIR = "/kaggle/input"
DATA_DIR = Path(DATA_DIR)
assert DATA_DIR.exists(), f"{DATA_DIR} not found: set DATA_DIR to your image folder"

files = sorted(str(p.relative_to(DATA_DIR)) for p in DATA_DIR.rglob("*")
               if p.suffix.lower() in IMG_EXT)
print(f"{len(files):,} images under {DATA_DIR}")
print("examples:", files[:3])
# If more than one dataset shows up here, set DATA_DIR to the one you want.
print(pd.Series([str(Path(f).parent) for f in files]).value_counts().head(15)
      .rename("images per folder (top 15)").to_string())

need_total = N_QUERY_SOURCES + N_NEGATIVE_SOURCES + N_DISTRACTORS
assert len(files) >= need_total, (
    f"{len(files):,} images found but the settings need {need_total:,}: "
    "lower N_DISTRACTORS (and the other counts if needed) or attach a larger dataset")

# %% [markdown]
# ## 2. Split the images
#
# | split | role |
# |---|---|
# | `query_source` | in the reference set; crops are cut from these and should be matched back |
# | `distractor` | in the reference set; never queried |
# | `negative_source` | **not** in the reference set; their crops should match nothing |
# | `train` | untouched here; reserved for training in later stages |
#
# Crop sources are restricted to larger images, so a 5% crop still has real pixels behind it.
# If the dataset has too few images with a short side of `MIN_SHORT_SIDE`, the largest available images are used and a warning is printed.

# %%
manifest_path = WORK_DIR / "manifest.csv"
if manifest_path.exists():
    manifest = pd.read_csv(manifest_path)
else:
    def image_size(rel):
        try:
            with Image.open(DATA_DIR / rel) as im:
                return im.size
        except Exception:
            return None                       # unreadable file: leave it out entirely

    order = np.random.default_rng(SEED).permutation(len(files))
    need_large = N_QUERY_SOURCES + N_NEGATIVE_SOURCES

    # Read image sizes in random order, stopping once enough large images have been seen.
    sizes, n_scanned, n_large = {}, 0, 0
    with ThreadPoolExecutor(16) as pool:
        for start in range(0, len(order), 2000):
            chunk = order[start:start + 2000]
            for i, size in zip(chunk, pool.map(image_size, [files[j] for j in chunk])):
                n_scanned += 1
                if size is not None:
                    sizes[int(i)] = size
                    n_large += min(size) >= MIN_SHORT_SIDE
            if n_large >= need_large:
                break
    short = np.array([min(s) for s in sizes.values()])
    print(f"read the size of {n_scanned:,} images ({n_scanned - len(sizes):,} unreadable)")
    print("short side (px) at the 5th/25th/50th/75th/95th percentile and max:",
          *np.percentile(short, [5, 25, 50, 75, 95, 100]).astype(int))

    # If the dataset does not have enough images of the requested size, use the largest ones it has.
    min_side = MIN_SHORT_SIDE
    if n_large < need_large:
        assert len(short) >= need_large, f"only {len(short):,} readable images"
        min_side = int(np.sort(short)[-need_large])
        print(f"\nWARNING: only {n_large:,} images have a short side >= {MIN_SHORT_SIDE} px, "
              f"so crop sources are images with a short side >= {min_side} px instead.\n"
              f"A 5% crop of such an image is only about {round(min_side * math.sqrt(0.05))} px "
              "on its short side before resizing. Use a higher-resolution dataset for final numbers.\n")

    large, rest = [], []
    for i in order:
        i = int(i)
        if len(large) == need_large:
            rest.append((files[i], 0, 0))     # crop sources are chosen: size not needed for the rest
        elif i in sizes:
            w, h = sizes[i]
            (large if min(w, h) >= min_side else rest).append((files[i], w, h))
    assert len(rest) >= N_DISTRACTORS, f"only {len(rest)} images left for distractors: lower N_DISTRACTORS"
    split = (["query_source"] * N_QUERY_SOURCES + ["negative_source"] * N_NEGATIVE_SOURCES
             + ["distractor"] * N_DISTRACTORS + ["train"] * (len(rest) - N_DISTRACTORS))
    manifest = pd.DataFrame(large + rest, columns=["path", "w", "h"])
    manifest["split"] = split
    manifest.to_csv(manifest_path, index=False)
print(manifest.split.value_counts().to_string())

# %% [markdown]
# ## 3. Define the crops
#
# Each crop keeps the artwork's aspect ratio and covers the stated fraction of its area, at a random position.
# The box is stored so later stages can reuse exactly the same crops and know where each one came from.

# %%
def crop_box(w, h, frac, rng):
    s = math.sqrt(frac)
    cw, ch = max(1, round(w * s)), max(1, round(h * s))
    x0 = int(rng.integers(0, w - cw + 1))
    y0 = int(rng.integers(0, h - ch + 1))
    return x0, y0, x0 + cw, y0 + ch

rows = []
for split, is_negative in [("query_source", False), ("negative_source", True)]:
    for src in manifest.index[manifest.split == split]:
        w, h = int(manifest.w[src]), int(manifest.h[src])
        for k, frac in enumerate(CROP_FRACTIONS):
            x0, y0, x1, y1 = crop_box(w, h, frac, np.random.default_rng([SEED, int(src), k]))
            rows.append(dict(source=int(src), path=manifest.path[src], frac=frac,
                             x0=x0, y0=y0, x1=x1, y1=y1,
                             crop_short_px=min(x1 - x0, y1 - y0), is_negative=is_negative))
queries = pd.DataFrame(rows)
queries.to_csv(WORK_DIR / "queries.csv", index=False)
print(f"{len(queries):,} queries")
print(queries.groupby("frac").crop_short_px.median().rename("median crop short side (px)").to_string())

# %% [markdown]
# ## 4. Load SSCD
#
# The TorchScript file is the model exactly as released: a ResNet-50 with GeM pooling and a 512-dimension, L2-normalized output.

# %%
def load_model():
    if SMOKE_TEST:
        import torchvision
        class StandIn(torch.nn.Module):
            def __init__(self):
                super().__init__()
                torch.manual_seed(0)
                self.net = torchvision.models.resnet18(weights=None)
                self.net.fc = torch.nn.Linear(512, 512)
            def forward(self, x):
                return F.normalize(self.net(x), dim=1)
        return StandIn().to(device).eval()
    path = WORK_DIR.parent / f"{MODEL_NAME}.torchscript.pt"
    if not path.exists():
        torch.hub.download_url_to_file(MODEL_URL, str(path))
    return torch.jit.load(str(path), map_location=device).eval()

model = load_model()

# %% [markdown]
# ## 5. Compute descriptors
#
# Preprocessing follows the SSCD README: resize directly to a square and normalize with ImageNet statistics.
# Crops are cut from the full-resolution image first and then resized, as a real detail shot would be.

# %%
to_input = transforms.Compose([
    transforms.Resize([INPUT_SIZE, INPUT_SIZE]),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

class ImageSet(Dataset):
    def __init__(self, paths, boxes=None):
        self.paths, self.boxes = list(paths), boxes
    def __len__(self):
        return len(self.paths)
    def __getitem__(self, i):
        try:
            with Image.open(DATA_DIR / self.paths[i]) as im:
                if self.boxes is None:
                    im.draft("RGB", (INPUT_SIZE * 2, INPUT_SIZE * 2))   # faster decode of big JPEGs
                im = im.convert("RGB")
                if self.boxes is not None:
                    im = im.crop(tuple(int(v) for v in self.boxes[i]))
                return to_input(im), True
        except Exception:
            return torch.zeros(3, INPUT_SIZE, INPUT_SIZE), False

@torch.no_grad()
def extract(name, paths, boxes=None):
    """Descriptors for a list of images (optionally cropped), cached in WORK_DIR/name.npz."""
    cache = WORK_DIR / f"{name}.npz"
    if cache.exists():
        d = np.load(cache)
        return d["desc"], d["ok"]
    loader = DataLoader(ImageSet(paths, boxes), batch_size=BATCH_SIZE, num_workers=NUM_WORKERS)
    descs, oks, t0 = [], [], time.time()
    for b, (x, ok) in enumerate(loader):
        descs.append(F.normalize(model(x.to(device)).float(), dim=1).cpu())
        oks.append(ok)
        if b % 20 == 0:
            print(f"  {name}: {min((b + 1) * BATCH_SIZE, len(paths)):,}/{len(paths):,} "
                  f"({time.time() - t0:.0f}s)")
    desc, ok = torch.cat(descs).numpy(), torch.cat(oks).numpy()
    desc[~ok] = 0                 # an unreadable image gets a zero vector, so it matches nothing
    np.savez(cache, desc=desc, ok=ok)
    return desc, ok

ref_idx = manifest.index[manifest.split.isin(["query_source", "distractor"])].to_numpy()
ref_pos = {int(src): pos for pos, src in enumerate(ref_idx)}      # manifest row -> reference position
ref_desc, ref_ok = extract("ref", manifest.path[ref_idx].tolist())

neg_idx = manifest.index[manifest.split == "negative_source"].to_numpy()
neg_desc, neg_ok = extract("neg_full", manifest.path[neg_idx].tolist())

q_desc, q_ok = extract("queries", queries.path.tolist(),
                       queries[["x0", "y0", "x1", "y1"]].to_numpy())
print("references:", ref_desc.shape, "| queries:", q_desc.shape,
      "| unreadable:", int((~ref_ok).sum() + (~q_ok).sum()))

# %% [markdown]
# ## 6. Handle duplicate artworks
#
# Art collections contain the same work more than once (different scans or uploads).
# Without this step, a crop that retrieves another scan of its own painting would be counted as an error.
#
# - A match counts as correct if it is the source image **or** a reference image whose full-image similarity to the source is above `DUP_SIM`.
# - A "no match" artwork is dropped if a near-duplicate of it sits in the reference set.
#
# This uses SSCD itself to find duplicates, which works because full-image matching is what SSCD is good at.

# %%
R = torch.from_numpy(ref_desc).to(device)

src_pos = np.array([ref_pos.get(int(s), -1) for s in queries.source])       # -1 for negatives
is_neg = queries.is_negative.to_numpy()

# duplicate groups for the query sources (rows follow the reference order, query sources first)
qs_pos = np.array([ref_pos[int(s)] for s in manifest.index[manifest.split == "query_source"]])
dup = (R[qs_pos] @ R.T > DUP_SIM).cpu().numpy()
dup[np.arange(len(qs_pos)), qs_pos] = True
row_of = {int(p): r for r, p in enumerate(qs_pos)}
print(f"query sources with at least one duplicate in the reference set: "
      f"{int((dup.sum(1) > 1).sum())} of {len(qs_pos)}")

# negatives that actually have a near-duplicate in the reference set are not valid negatives
neg_max = (torch.from_numpy(neg_desc).to(device) @ R.T).max(1).values.cpu().numpy()
bad_neg = set(neg_idx[(neg_max > DUP_SIM) | ~neg_ok].tolist())
bad_src = set(int(ref_idx[p]) for p in qs_pos if not ref_ok[p])
keep = q_ok & ~queries.source.isin(bad_neg | bad_src).to_numpy()
print(f"dropped {len(bad_neg)} negative sources (duplicate in reference set or unreadable), "
      f"{len(bad_src)} unreadable query sources")

# %% [markdown]
# ## 7. Match crops against the reference set

# %%
Q = torch.from_numpy(q_desc).to(device)
top_scores, top_ids = [], []
for start in range(0, len(Q), 2048):
    s, i = (Q[start:start + 2048] @ R.T).topk(min(TOP_K, len(R)), dim=1)
    top_scores.append(s.cpu()); top_ids.append(i.cpu())
top_scores, top_ids = torch.cat(top_scores).numpy(), torch.cat(top_ids).numpy()

# is each retrieved reference the source artwork (or a duplicate of it)?
hit = np.zeros(top_ids.shape, dtype=bool)
for j in np.flatnonzero(~is_neg):
    hit[j] = dup[row_of[src_pos[j]], top_ids[j]]

queries["top1_score"] = top_scores[:, 0]
queries["top1_ref"] = ref_idx[top_ids[:, 0]]
queries["correct1"] = hit[:, 0]
queries["correct5"] = hit[:, :5].any(1)
true_sim = np.full(len(queries), np.nan, dtype=np.float32)
true_sim[~is_neg] = (q_desc[~is_neg] * ref_desc[src_pos[~is_neg]]).sum(1)
queries["true_sim"] = true_sim       # similarity between a crop and its own source
queries["keep"] = keep
queries.to_csv(WORK_DIR / "query_results.csv", index=False)

# %% [markdown]
# ## 8. Results per crop size
#
# - **recall@1 / recall@5:** the source artwork is the top match / among the top five.
# - **µAP:** SSCD's metric. All queries (matches and "no match" crops) are ranked by their top score using one global threshold. Simplified here to one prediction per query.
# - **recall at 0.75 / false positives at 0.75:** what a deployed system using the README's threshold would get.
# - **true-pair similarity:** the cosine similarity between a crop and its own source.

# %%
def micro_ap(scores, correct, n_pos):
    order = np.argsort(-scores)
    c = correct[order]
    precision = np.cumsum(c) / np.arange(1, len(c) + 1)
    return float((precision * c).sum() / n_pos)

rows = []
for frac in CROP_FRACTIONS:
    m = keep & (queries.frac.to_numpy() == frac)
    pos, neg = m & ~is_neg, m & is_neg
    c1, score = queries.correct1.to_numpy(), queries.top1_score.to_numpy()
    rows.append({
        "crop area": f"{frac:.0%}",
        "frac": frac,
        "positives": int(pos.sum()),
        "negatives": int(neg.sum()),
        "recall@1": c1[pos].mean(),
        "recall@5": queries.correct5.to_numpy()[pos].mean(),
        "uAP": micro_ap(score[m], (c1 & ~is_neg)[m], pos.sum()),
        f"recall at {COPY_THRESHOLD}": (c1 & (score > COPY_THRESHOLD))[pos].mean(),
        f"false positives at {COPY_THRESHOLD}": (score[neg] > COPY_THRESHOLD).mean() if neg.any() else np.nan,
        "true-pair similarity": float(np.nanmean(true_sim[pos])),
        "negative top-1 similarity": score[neg].mean() if neg.any() else np.nan,
    })
results = pd.DataFrame(rows)
results.to_csv(WORK_DIR / "results.csv", index=False)
if SMOKE_TEST:
    print("SMOKE TEST: random stand-in model on synthetic images. These numbers mean nothing.")
if results["recall@1"].iloc[0] < 0.99 and not SMOKE_TEST:
    print("WARNING: recall@1 at 100% crop should be about 1.0 (the query is the reference image). Check the pipeline.")
print(results.drop(columns="frac").round(3).to_string(index=False))

# %%
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
x = results.frac * 100
ax[0].plot(x, results["recall@1"], "o-", label="recall@1")
ax[0].plot(x, results["recall@5"], "s--", label="recall@5")
ax[0].plot(x, results["uAP"], "^-", label="µAP")
ax[0].set_ylabel("score"); ax[0].set_ylim(0, 1.02); ax[0].set_title("SSCD accuracy by crop size")
ax[1].plot(x, results["true-pair similarity"], "o-", label="crop vs its own source")
ax[1].plot(x, results["negative top-1 similarity"], "s--", label="'no match' crop vs best reference")
ax[1].axhline(COPY_THRESHOLD, color="gray", ls=":", label=f"threshold {COPY_THRESHOLD}")
ax[1].set_ylabel("cosine similarity"); ax[1].set_title("Similarity by crop size")
for a in ax:
    a.set_xscale("log"); a.set_xticks(list(x)); a.set_xticklabels([f"{v:g}%" for v in x])
    a.invert_xaxis(); a.set_xlabel("crop area (% of the artwork)"); a.grid(alpha=0.3); a.legend()
fig.tight_layout(); fig.savefig(WORK_DIR / "accuracy_by_crop_size.png", dpi=150); plt.show()

# %% [markdown]
# ### Score distributions
#
# For one threshold to work, the blue histogram (crops against their own source) has to sit to the right of the orange one ("no match" crops against their best reference).

# %%
fig, axes = plt.subplots(2, math.ceil(len(CROP_FRACTIONS) / 2), figsize=(14, 6), sharex=True)
bins = np.linspace(-0.1, 1, 45)
for a, frac in zip(axes.ravel(), CROP_FRACTIONS):
    m = keep & (queries.frac.to_numpy() == frac)
    a.hist(true_sim[m & ~is_neg], bins=bins, alpha=0.6, density=True, label="crop vs own source")
    a.hist(queries.top1_score.to_numpy()[m & is_neg], bins=bins, alpha=0.6, density=True, label="'no match' top-1")
    a.axvline(COPY_THRESHOLD, color="gray", ls=":"); a.set_title(f"crop area {frac:.0%}")
axes.ravel()[0].legend(fontsize=8)
for a in axes[-1]:
    a.set_xlabel("cosine similarity")
fig.tight_layout(); fig.savefig(WORK_DIR / "score_distributions.png", dpi=150); plt.show()

# %% [markdown]
# ## 9. Look at failures
#
# Each row: the query crop, its source artwork with the crop outlined, and what SSCD retrieved instead.

# %%
def show_failures(frac, n=5):
    m = keep & ~is_neg & (queries.frac.to_numpy() == frac) & ~queries.correct1.to_numpy()
    fails = queries[m].head(n)
    if fails.empty:
        print(f"no failures at crop area {frac:.0%}")
        return
    fig, axes = plt.subplots(len(fails), 3, figsize=(10, 3.3 * len(fails)), squeeze=False)
    for ax_row, (_, q) in zip(axes, fails.iterrows()):
        src = Image.open(DATA_DIR / q.path).convert("RGB")
        box = (q.x0, q.y0, q.x1, q.y1)
        outlined = src.copy()
        ImageDraw.Draw(outlined).rectangle(box, outline=(255, 0, 0), width=max(3, src.width // 150))
        got = Image.open(DATA_DIR / manifest.path[q.top1_ref]).convert("RGB")
        for a, im, title in zip(ax_row, [src.crop(box), outlined, got],
                                [f"query ({frac:.0%} crop)", f"source (sim {q.true_sim:.2f})",
                                 f"retrieved (sim {q.top1_score:.2f})"]):
            im.thumbnail((500, 500)); a.imshow(im); a.set_title(title, fontsize=9); a.axis("off")
    fig.tight_layout(); fig.savefig(WORK_DIR / f"failures_{int(frac * 100)}pct.png", dpi=120); plt.show()

show_failures(CROP_FRACTIONS[-1])
show_failures(CROP_FRACTIONS[-2])

# %% [markdown]
# ## What this gives the next stages
#
# - `manifest.csv`: the split. Later stages must train only on the `train` rows.
# - `queries.csv`: the exact crops and their boxes, so every method is tested on the same queries.
# - `results.csv` and `query_results.csv`: the SSCD baseline to beat.
# - `ref.npz`, `queries.npz`: cached baseline descriptors.
#
# Stage 2 keeps the model frozen and pools SSCD's feature grid by region instead of over the whole image.
