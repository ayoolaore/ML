# %% [markdown]
# # Stage 2: regional descriptors from SSCD's feature grid, with no training
#
# Stage 1 measured how SSCD's accuracy falls as the query becomes a smaller crop of the artwork.
# This notebook asks **why** it falls, using the released weights unchanged.
#
# SSCD turns an image into a grid of features (10x10 cells for a 320-pixel input) and averages the whole grid into one descriptor.
# A small crop then has to match a descriptor that is mostly made of the rest of the painting. Two things could be going wrong:
#
# - **Dilution:** the crop's content is a small share of the reference descriptor.
# - **Scale:** the crop is magnified (a 5% crop is shown about 4.5x larger than it appears inside the reference), and the features are not scale-invariant.
#
# The experiment separates them with a 2x2 design, tested on the same crops as Stage 1:
#
# | | reference at 320 px | reference at 640 px |
# |---|---|---|
# | **one descriptor for the whole image** | Stage 1 baseline | reduces the scale gap only |
# | **30 regional descriptors per image** | removes dilution only | both |
#
# It also reports an **upper bound**: the descriptor pooled from exactly the region the crop came from.
# If even that does not match the crop, no choice of regions can fix it and the features themselves need training (Stage 3).
#
# **To run on Kaggle:** attach the same artwork dataset as Stage 1, turn on the GPU and Internet, then run all cells.
# If the Stage 1 output folder is not available, this notebook rebuilds the same split and crops from the same seed.

# %%
import os, json, math, time
from pathlib import Path

ON_KAGGLE = Path("/kaggle/working").exists()
SMOKE_TEST = os.environ.get("SMOKE_TEST") == "1"   # tiny local run with a stand-in model, to check the code

DATA_DIR = None            # same image folder as Stage 1; None = everything under /kaggle/input
STAGE1_DIR = None          # Stage 1 output folder; None = look for it, and rebuild the split if it is not found
WORK_DIR = Path("/kaggle/working/stage2") if ON_KAGGLE else Path("work/stage2")

# These must match Stage 1.
SEED = 82
N_QUERY_SOURCES = 1000
N_DISTRACTORS = 9000
N_NEGATIVE_SOURCES = 1000
CROP_FRACTIONS = [1.0, 0.75, 0.50, 0.25, 0.10, 0.05]
MIN_SHORT_SIDE = 800
DUP_SIM = 0.75
TOP_K = 10

QUERY_SIZE = 320                       # crops are always resized to this, as in Stage 1
REF_SIZES = [320, 640]                 # reference images are described at each of these sizes
REGION_SCALES = [1.0, 0.7, 0.5, 0.3]   # window side as a fraction of the image side (the first must be 1.0)
REGIONS_PER_SIDE = [1, 2, 3, 4]        # windows per side at each scale: 1 + 4 + 9 + 16 = 30 regions

BATCH_SIZE = 48
NUM_WORKERS = 4
MODEL_NAME = "sscd_disc_mixup"
MODEL_URL = "https://dl.fbaipublicfiles.com/sscd-copy-detection/" + MODEL_NAME

if SMOKE_TEST:
    WORK_DIR = Path(os.environ.get("SMOKE_WORK", "work/smoke_stage2"))
    N_QUERY_SOURCES, N_DISTRACTORS, N_NEGATIVE_SOURCES = 10, 30, 10
    MIN_SHORT_SIDE, QUERY_SIZE, REF_SIZES, BATCH_SIZE, NUM_WORKERS = 400, 96, [96, 192], 16, 0
    DUP_SIM = 0.9999

assert REGION_SCALES[0] == 1.0 and len(REGION_SCALES) == len(REGIONS_PER_SIDE)
WORK_DIR.mkdir(parents=True, exist_ok=True)

# %%
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torchvision
import matplotlib.pyplot as plt
from concurrent.futures import ThreadPoolExecutor
from PIL import Image, ImageDraw
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.ops import roi_align

Image.MAX_IMAGE_PIXELS = 400_000_000
device = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", device, "| torch", torch.__version__)

config = dict(seed=SEED, n_query=N_QUERY_SOURCES, n_distractors=N_DISTRACTORS, n_negative=N_NEGATIVE_SOURCES,
              fractions=CROP_FRACTIONS, min_short_side=MIN_SHORT_SIDE, query_size=QUERY_SIZE,
              ref_sizes=REF_SIZES, region_scales=REGION_SCALES, regions_per_side=REGIONS_PER_SIDE,
              model="stand-in" if SMOKE_TEST else MODEL_NAME)
config_path = WORK_DIR / "config.json"
if config_path.exists():
    assert json.loads(config_path.read_text()) == config, (
        f"Settings changed since the cache in {WORK_DIR} was made. Delete that folder (or change WORK_DIR) and run again.")
else:
    config_path.write_text(json.dumps(config, indent=2))

if SMOKE_TEST:
    DATA_DIR = Path("work/smoke_stage1/smoke_images")     # made by the Stage 1 smoke test
elif DATA_DIR is None:
    DATA_DIR = "/kaggle/input"
DATA_DIR = Path(DATA_DIR)
assert DATA_DIR.exists(), f"{DATA_DIR} not found: set DATA_DIR to your image folder"

# %% [markdown]
# ## 1. The split and the crops
#
# Every method has to be tested on the crops Stage 1 used. They are taken from the Stage 1 output folder if it can be found.
# Otherwise they are rebuilt with Stage 1's code and seed, which gives the same split for the same dataset and settings.

# %%
IMG_EXT = {".jpg", ".jpeg", ".png"}

def find_stage1():
    if STAGE1_DIR is not None:
        places = [Path(STAGE1_DIR)]
    elif SMOKE_TEST:
        places = [Path(os.environ.get("SMOKE_STAGE1", "work/smoke_stage1"))]
    else:
        inp = Path("/kaggle/input")
        places = [Path("/kaggle/working/stage1"), Path("work/stage1"),
                  *[p for depth in ("*", "*/*", "*/*/*", "*/*/*/*") for p in sorted(inp.glob(depth + "/stage1"))]]
    return next((p for p in places if (p / "manifest.csv").exists() and (p / "queries.csv").exists()), None)

def crop_box(w, h, frac, rng):
    s = math.sqrt(frac)
    cw, ch = max(1, round(w * s)), max(1, round(h * s))
    x0 = int(rng.integers(0, w - cw + 1))
    y0 = int(rng.integers(0, h - ch + 1))
    return x0, y0, x0 + cw, y0 + ch

def rebuild_split():
    """Stage 1's split and crops, from the same seed."""
    files = sorted(str(p.relative_to(DATA_DIR)) for p in DATA_DIR.rglob("*") if p.suffix.lower() in IMG_EXT)
    print(f"{len(files):,} images under {DATA_DIR}")

    def image_size(rel):
        try:
            with Image.open(DATA_DIR / rel) as im:
                return im.size
        except Exception:
            return None

    order = np.random.default_rng(SEED).permutation(len(files))
    need_large = N_QUERY_SOURCES + N_NEGATIVE_SOURCES
    sizes, n_large = {}, 0
    with ThreadPoolExecutor(16) as pool:
        for start in range(0, len(order), 2000):
            chunk = order[start:start + 2000]
            for i, size in zip(chunk, pool.map(image_size, [files[j] for j in chunk])):
                if size is not None:
                    sizes[int(i)] = size
                    n_large += min(size) >= MIN_SHORT_SIDE
            if n_large >= need_large:
                break
    min_side = MIN_SHORT_SIDE
    if n_large < need_large:
        short = np.array([min(s) for s in sizes.values()])
        assert len(short) >= need_large, f"only {len(short):,} readable images"
        min_side = int(np.sort(short)[-need_large])
        print(f"WARNING: too few images with a short side >= {MIN_SHORT_SIDE} px; using >= {min_side} px instead")
    large, rest = [], []
    for i in order:
        i = int(i)
        if len(large) == need_large:
            rest.append((files[i], 0, 0))
        elif i in sizes:
            w, h = sizes[i]
            (large if min(w, h) >= min_side else rest).append((files[i], w, h))
    assert len(rest) >= N_DISTRACTORS, f"only {len(rest)} images left for distractors: lower N_DISTRACTORS"
    manifest = pd.DataFrame(large + rest, columns=["path", "w", "h"])
    manifest["split"] = (["query_source"] * N_QUERY_SOURCES + ["negative_source"] * N_NEGATIVE_SOURCES
                         + ["distractor"] * N_DISTRACTORS + ["train"] * (len(rest) - N_DISTRACTORS))
    rows = []
    for split, is_negative in [("query_source", False), ("negative_source", True)]:
        for src in manifest.index[manifest.split == split]:
            w, h = int(manifest.w[src]), int(manifest.h[src])
            for k, frac in enumerate(CROP_FRACTIONS):
                x0, y0, x1, y1 = crop_box(w, h, frac, np.random.default_rng([SEED, int(src), k]))
                rows.append(dict(source=int(src), path=manifest.path[src], frac=frac, x0=x0, y0=y0, x1=x1, y1=y1,
                                 crop_short_px=min(x1 - x0, y1 - y0), is_negative=is_negative))
    return manifest, pd.DataFrame(rows)

stage1_results = None
if (WORK_DIR / "manifest.csv").exists() and (WORK_DIR / "queries.csv").exists():
    manifest, queries = pd.read_csv(WORK_DIR / "manifest.csv"), pd.read_csv(WORK_DIR / "queries.csv")
    print("split and crops: reusing the copy in", WORK_DIR)
else:
    stage1 = find_stage1()
    if stage1 is not None:
        print("split and crops: taken from Stage 1 output in", stage1)
        manifest = pd.read_csv(stage1 / "manifest.csv")
        queries = pd.read_csv(stage1 / "queries.csv")[
            ["source", "path", "frac", "x0", "y0", "x1", "y1", "crop_short_px", "is_negative"]]
        if (stage1 / "results.csv").exists():
            pd.read_csv(stage1 / "results.csv").to_csv(WORK_DIR / "stage1_results.csv", index=False)
    else:
        print("split and crops: Stage 1 output not found, rebuilding from the same seed")
        manifest, queries = rebuild_split()
    manifest.to_csv(WORK_DIR / "manifest.csv", index=False)
    queries.to_csv(WORK_DIR / "queries.csv", index=False)
if (WORK_DIR / "stage1_results.csv").exists():
    stage1_results = pd.read_csv(WORK_DIR / "stage1_results.csv")

n_frac = len(CROP_FRACTIONS)
assert len(queries) == (N_QUERY_SOURCES + N_NEGATIVE_SOURCES) * n_frac, "queries do not match the settings above"
assert np.allclose(queries.frac.to_numpy().reshape(-1, n_frac), CROP_FRACTIONS), "queries do not match CROP_FRACTIONS"
assert (queries.source.to_numpy().reshape(-1, n_frac) == queries.source.to_numpy()[::n_frac, None]).all()
assert (DATA_DIR / manifest.path[0]).exists(), f"{manifest.path[0]} not found under {DATA_DIR}: set DATA_DIR as in Stage 1"
print(manifest.split.value_counts().to_string())
print(f"{len(queries):,} queries")

# %% [markdown]
# ## 2. Load SSCD with its feature grid exposed
#
# Stage 1 used the TorchScript file, which only returns the final descriptor.
# Here the same network is built from the torchvision-format weights so the grid before pooling can be reached.
# SSCD's own code defines it as a torchvision ResNet-50 whose average pooling is replaced by GeM pooling (p = 3),
# followed by a linear layer to 512 dimensions and L2 normalization.
#
# The cell then checks that this rebuilt model gives the same descriptors as the TorchScript model.

# %%
class SSCD(torch.nn.Module):
    """SSCD's ResNet written out in three steps: feature grid -> pooled features -> descriptor."""
    def __init__(self, net, p=3.0):
        super().__init__()
        self.net, self.p = net, p

    def grid_p(self, x):
        """Feature grid raised to the power p, shape (B, C, G, G). The mean of any region of it is that region's GeM pool."""
        n = self.net
        x = n.maxpool(n.relu(n.bn1(n.conv1(x))))
        x = n.layer4(n.layer3(n.layer2(n.layer1(x))))
        return x.clamp(min=1e-6).pow(self.p)

    def describe(self, pooled):
        """(..., C) means of the powered grid -> (..., 512) L2-normalized descriptors."""
        return F.normalize(self.net.fc(pooled.pow(1.0 / self.p)), dim=-1)

    def forward(self, x):
        return self.describe(self.grid_p(x).mean(dim=(2, 3)))

def fetch(name):
    path = WORK_DIR.parent / name
    if not path.exists():
        torch.hub.download_url_to_file(f"{MODEL_URL}.{name.split('.', 1)[1]}", str(path))
    return path

def load_model():
    if SMOKE_TEST:
        torch.manual_seed(0)
        return SSCD(torchvision.models.resnet18(weights=None, num_classes=512)).to(device).eval()
    state = torch.load(fetch(f"{MODEL_NAME}.torchvision.pt"), map_location="cpu")
    state = state.get("state_dict", state)
    state = {k.removeprefix("backbone."): v for k, v in state.items()}      # accept either naming of the keys
    net = torchvision.models.resnet50(weights=None, num_classes=512)
    net.load_state_dict(state)
    return SSCD(net).to(device).eval()

model = load_model()

def to_input(size):
    return transforms.Compose([
        transforms.Resize([size, size]),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

if not SMOKE_TEST:
    reference_model = torch.jit.load(str(fetch(f"{MODEL_NAME}.torchscript.pt")), map_location=device).eval()
    paths = manifest.path[manifest.split == "distractor"].head(16)
    x = torch.stack([to_input(QUERY_SIZE)(Image.open(DATA_DIR / p).convert("RGB")) for p in paths]).to(device)
    with torch.no_grad():
        agreement = (model(x) * F.normalize(reference_model(x).float(), dim=1)).sum(1)
    print(f"rebuilt model vs TorchScript model, cosine similarity on 16 images: min {agreement.min():.5f}")
    assert agreement.min() > 0.999, "the rebuilt model does not reproduce SSCD: do not trust results below"
    del reference_model

# %% [markdown]
# ## 3. Regions
#
# Each reference image gets one descriptor per window. The windows slide over the feature grid at four scales:
# the whole image, then windows covering 70%, 50% and 30% of each side.
# The first region is the whole image, so it is exactly SSCD's standard descriptor.

# %%
def windows(G):
    """For each scale: (window side in grid cells, start positions along one axis)."""
    out = []
    for scale, n in zip(REGION_SCALES, REGIONS_PER_SIDE):
        s = max(1, round(scale * G))
        out.append((s, np.unique(np.round(np.linspace(0, G - s, n)).astype(int))))
    return out

def region_boxes(G):
    """Boxes (x0, y0, x1, y1) as fractions of the image, in the order region_descriptors returns them."""
    return np.array([[x / G, y / G, (x + s) / G, (y + s) / G]
                     for s, pos in windows(G) for y in pos for x in pos], dtype=np.float32)

def region_descriptors(gp):
    """Powered grid (B, C, G, G) -> one descriptor per window, (B, n_regions, 512)."""
    pooled = []
    for s, pos in windows(gp.shape[-1]):
        means = F.avg_pool2d(gp, s, stride=1)[:, :, pos][:, :, :, pos]     # mean over each s x s window
        pooled.append(means.flatten(2).transpose(1, 2))
    return model.describe(torch.cat(pooled, dim=1))

grid_side = {}
with torch.no_grad():
    for size in REF_SIZES:
        grid_side[size] = model.grid_p(torch.zeros(1, 3, size, size, device=device)).shape[-1]
        boxes = region_boxes(grid_side[size])
        print(f"reference {size} px: {grid_side[size]}x{grid_side[size]} grid, {len(boxes)} regions, "
              f"window sides {[s for s, _ in windows(grid_side[size])]} cells")

# %% [markdown]
# ## 4. Compute descriptors
#
# - **References:** 30 regional descriptors per image at each reference size.
# - **Upper bound:** for each crop, the descriptor pooled from exactly the crop's box in its source image (RoIAlign on the grid).
# - **Queries:** SSCD's standard descriptor of each crop, as in Stage 1.

# %%
class WholeImages(Dataset):
    """Each image once, resized to every size in `sizes`."""
    def __init__(self, paths, sizes):
        self.paths, self.sizes = list(paths), list(sizes)
        self.tf = [to_input(s) for s in self.sizes]
    def __len__(self):
        return len(self.paths)
    def __getitem__(self, i):
        try:
            with Image.open(DATA_DIR / self.paths[i]) as im:
                im.draft("RGB", (max(self.sizes) * 2, max(self.sizes) * 2))    # faster decode of big JPEGs
                im = im.convert("RGB")
                return [tf(im) for tf in self.tf], True
        except Exception:
            return [torch.zeros(3, s, s) for s in self.sizes], False

class CropGroups(Dataset):
    """All crops of one source image at a time, so each large image is decoded once."""
    def __init__(self, paths, boxes):
        self.paths, self.boxes, self.tf = list(paths), boxes, to_input(QUERY_SIZE)
    def __len__(self):
        return len(self.paths)
    def __getitem__(self, i):
        try:
            with Image.open(DATA_DIR / self.paths[i]) as im:
                im = im.convert("RGB")
                return torch.stack([self.tf(im.crop(tuple(int(v) for v in b))) for b in self.boxes[i]]), True
        except Exception:
            return torch.zeros(len(self.boxes[i]), 3, QUERY_SIZE, QUERY_SIZE), False

@torch.no_grad()
def extract_whole(name, paths, sizes, exact=None):
    """Regional descriptors of whole images. Returns ({size: (N, n_regions, 512)}, {size: exact-region descriptors}, ok).

    exact: {image position: (query rows, their boxes as fractions of the image)}.
    """
    cache = WORK_DIR / f"{name}.npz"
    if cache.exists():
        d = np.load(cache)
        return {s: d[f"reg{s}"] for s in sizes}, {s: d[f"exact{s}"] for s in sizes}, d["ok"]
    loader = DataLoader(WholeImages(paths, sizes), batch_size=BATCH_SIZE, num_workers=NUM_WORKERS)
    regs, oks, t0 = {s: [] for s in sizes}, [], time.time()
    exact_desc = {s: np.zeros((len(queries) if exact else 0, 512), np.float32) for s in sizes}
    for b, (xs, ok) in enumerate(loader):
        first = b * BATCH_SIZE
        for s, x in zip(sizes, xs):
            gp = model.grid_p(x.to(device))
            regs[s].append(region_descriptors(gp).cpu().numpy().astype(np.float16))
            rows, rois = [], []
            for j in range(len(x)):
                if exact and first + j in exact:
                    q_rows, q_boxes = exact[first + j]
                    rows += list(q_rows)
                    rois += [[j, *(box * gp.shape[-1])] for box in q_boxes]
            if rows:
                rois = torch.tensor(np.array(rois), dtype=gp.dtype, device=device)
                pooled = roi_align(gp, rois, output_size=1, aligned=True).flatten(1)
                exact_desc[s][rows] = model.describe(pooled).cpu().numpy()
        oks.append(ok)
        if b % 20 == 0:
            print(f"  {name}: {min(first + BATCH_SIZE, len(paths)):,}/{len(paths):,} ({time.time() - t0:.0f}s)")
    regs, ok = {s: np.concatenate(regs[s]) for s in sizes}, torch.cat(oks).numpy()
    for s in sizes:
        regs[s][~ok] = 0              # an unreadable image gets zero vectors, so it matches nothing
    np.savez(cache, ok=ok, **{f"reg{s}": regs[s] for s in sizes}, **{f"exact{s}": exact_desc[s] for s in sizes})
    return regs, exact_desc, ok

@torch.no_grad()
def extract_crops(name, paths, boxes):
    cache = WORK_DIR / f"{name}.npz"
    if cache.exists():
        d = np.load(cache)
        return d["desc"], d["ok"]
    per_batch = max(1, BATCH_SIZE // n_frac)
    loader = DataLoader(CropGroups(paths, boxes), batch_size=per_batch, num_workers=NUM_WORKERS)
    descs, oks, t0 = [], [], time.time()
    for b, (x, ok) in enumerate(loader):
        descs.append(model(x.flatten(0, 1).to(device)).cpu())
        oks.append(ok.repeat_interleave(n_frac))
        if b % 20 == 0:
            print(f"  {name}: {min((b + 1) * per_batch, len(paths)):,}/{len(paths):,} source images ({time.time() - t0:.0f}s)")
    desc, ok = torch.cat(descs).numpy(), torch.cat(oks).numpy()
    desc[~ok] = 0
    np.savez(cache, desc=desc, ok=ok)
    return desc, ok

ref_idx = manifest.index[manifest.split.isin(["query_source", "distractor"])].to_numpy()
ref_pos = {int(src): pos for pos, src in enumerate(ref_idx)}      # manifest row -> reference position
is_neg = queries.is_negative.to_numpy()
src_pos = np.array([ref_pos.get(int(s), -1) for s in queries.source])       # -1 for "no match" crops

# crop boxes as fractions of the source image
wh = manifest.loc[queries.source, ["w", "h"]].to_numpy(dtype=np.float32)
q_boxes = queries[["x0", "y0", "x1", "y1"]].to_numpy(dtype=np.float32) / np.tile(wh, 2)
exact_request = {int(p): (np.flatnonzero(src_pos == p), q_boxes[src_pos == p]) for p in np.unique(src_pos[~is_neg])}

ref_reg, exact_desc, ref_ok = extract_whole("ref", manifest.path[ref_idx].tolist(), REF_SIZES, exact_request)

neg_idx = manifest.index[manifest.split == "negative_source"].to_numpy()
neg_reg, _, neg_ok = extract_whole("neg_full", manifest.path[neg_idx].tolist(), REF_SIZES[:1])

q_desc, q_ok = extract_crops("queries", queries.path.to_numpy()[::n_frac],
                             queries[["x0", "y0", "x1", "y1"]].to_numpy().reshape(-1, n_frac, 4))
print("references:", {s: r.shape for s, r in ref_reg.items()}, "| queries:", q_desc.shape,
      "| unreadable:", int((~ref_ok).sum() + (~q_ok).sum()))

# %% [markdown]
# ## 5. Duplicate artworks
#
# Same rule as Stage 1, using the whole-image descriptor at the first reference size:
# a match counts if it is the source or a near-duplicate of it, and "no match" artworks with a near-duplicate in the reference set are dropped.

# %%
R0 = torch.from_numpy(ref_reg[REF_SIZES[0]][:, 0].astype(np.float32)).to(device)
qs_pos = np.array([ref_pos[int(s)] for s in manifest.index[manifest.split == "query_source"]])
dup = (R0[qs_pos] @ R0.T > DUP_SIM)
dup[torch.arange(len(qs_pos)), torch.from_numpy(qs_pos).to(device)] = True
row_of = np.full(len(ref_idx), -1)
row_of[qs_pos] = np.arange(len(qs_pos))
dup_row = torch.from_numpy(np.where(is_neg, -1, row_of[src_pos.clip(min=0)])).to(device)   # row of `dup` per query
print(f"query sources with at least one duplicate in the reference set: {int((dup.sum(1) > 1).sum())} of {len(qs_pos)}")

neg_full = torch.from_numpy(neg_reg[REF_SIZES[0]][:, 0].astype(np.float32)).to(device)
neg_max = (neg_full @ R0.T).max(1).values.cpu().numpy()
bad_neg = set(neg_idx[(neg_max > DUP_SIM) | ~neg_ok].tolist())
bad_src = set(int(ref_idx[p]) for p in qs_pos if not ref_ok[p])
keep = q_ok & ~queries.source.isin(bad_neg | bad_src).to_numpy()
print(f"dropped {len(bad_neg)} negative sources (duplicate in reference set or unreadable), "
      f"{len(bad_src)} unreadable query sources")

# %% [markdown]
# ## 6. Match
#
# A query's score against a reference image is its best cosine similarity over that image's regions.
# With one region per image this is exactly Stage 1's matching.

# %%
Q = torch.from_numpy(q_desc).to(device)
src_pos_t = torch.from_numpy(src_pos.clip(min=0)).to(device)

@torch.no_grad()
def match(R, chunk=256):
    """R: (n_ref, n_regions, 512). Returns per-query arrays."""
    n_ref, n_reg, d = R.shape
    flat = R.reshape(-1, d)
    out = {k: [] for k in ["top1_score", "top1_pos", "correct1", "correct5", "true_sim", "true_region", "other_best"]}
    for start in range(0, len(Q), chunk):
        sl = slice(start, start + chunk)
        best, region = (Q[sl] @ flat.T).view(-1, n_ref, n_reg).max(dim=2)       # best region of every reference
        top_s, top_i = best.topk(min(TOP_K, n_ref), dim=1)
        same = torch.zeros_like(best, dtype=torch.bool)                         # source artwork or a duplicate of it
        pos = dup_row[sl] >= 0
        same[pos] = dup[dup_row[sl][pos]]
        hit = same.gather(1, top_i)
        out["top1_score"].append(top_s[:, 0]); out["top1_pos"].append(top_i[:, 0])
        out["correct1"].append(hit[:, 0]); out["correct5"].append(hit[:, :5].any(1))
        out["true_sim"].append(best.gather(1, src_pos_t[sl, None])[:, 0])
        out["true_region"].append(region.gather(1, src_pos_t[sl, None])[:, 0])
        out["other_best"].append(best.masked_fill(same, -2).max(1).values)      # best score from a different artwork
    out = {k: torch.cat(v).cpu().numpy() for k, v in out.items()}
    out["true_sim"] = np.where(is_neg, np.nan, out["true_sim"])
    return out

def box_iou(a, b):
    w = (np.minimum(a[:, 2], b[:, 2]) - np.maximum(a[:, 0], b[:, 0])).clip(min=0)
    h = (np.minimum(a[:, 3], b[:, 3]) - np.maximum(a[:, 1], b[:, 1])).clip(min=0)
    area = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])
    return w * h / (area(a) + area(b) - w * h)

matches, method_size = {}, {}
for size in REF_SIZES:
    R = torch.from_numpy(ref_reg[size].astype(np.float32)).to(device)
    n_regions = R.shape[1]
    whole, regional = f"whole image, reference {size}", f"{n_regions} regions, reference {size}"
    matches[whole] = match(R[:, :1])
    matches[regional] = match(R)
    method_size[whole] = method_size[regional] = size
    # how well the best-matching region of the source lines up with where the crop really came from
    matches[regional]["iou"] = box_iou(region_boxes(grid_side[size])[matches[regional]["true_region"]], q_boxes)
    # upper bound: the descriptor pooled from exactly the crop's box, competing with every other artwork's regions
    sim = (q_desc * exact_desc[size]).sum(1)
    matches[f"exact region, reference {size}"] = dict(true_sim=np.where(is_neg, np.nan, sim),
                                                      correct1=sim > matches[regional]["other_best"])
    del R

# %% [markdown]
# ## 7. Results
#
# - **recall@1:** the source artwork is the top match.
# - **µAP:** all queries, including "no match" crops, ranked by top score with one global threshold. Taking the best of 30 regions also raises the scores of wrong matches, and µAP is where that cost shows.
# - **true-pair similarity:** between a crop and its own source (best region).
# - **region overlap:** IoU between the best-matching region of the source and the crop's true box, a rough measure of localization.
# - **exact region** rows are the upper bound. They have no µAP because the box is only known for true pairs.

# %%
def micro_ap(scores, correct, n_pos):
    order = np.argsort(-scores)
    c = correct[order]
    precision = np.cumsum(c) / np.arange(1, len(c) + 1)
    return float((precision * c).sum() / n_pos)

fracs = queries.frac.to_numpy()
rows = []
for method, m in matches.items():
    for frac in CROP_FRACTIONS:
        sel = keep & (fracs == frac)
        pos, neg = sel & ~is_neg, sel & is_neg
        row = {"method": method, "frac": frac, "recall@1": m["correct1"][pos].mean(),
               "true-pair similarity": float(np.nanmean(m["true_sim"][pos]))}
        if "top1_score" in m:
            row["recall@5"] = m["correct5"][pos].mean()
            row["uAP"] = micro_ap(m["top1_score"][sel], (m["correct1"] & ~is_neg)[sel], pos.sum())
            row["negative top-1 similarity"] = m["top1_score"][neg].mean() if neg.any() else np.nan
        if "iou" in m:
            row["region overlap (IoU)"] = m["iou"][pos].mean()
        rows.append(row)
results = pd.DataFrame(rows)
results.to_csv(WORK_DIR / "results.csv", index=False)

per_query = queries.copy()
per_query["keep"] = keep
for method, m in matches.items():
    for key in ["correct1", "true_sim", "top1_score", "true_region"]:
        if key in m:
            per_query[f"{method} | {key}"] = m[key]
per_query.to_csv(WORK_DIR / "query_results.csv", index=False)

def table(metric):
    t = results.pivot(index="method", columns="frac", values=metric).reindex(matches.keys())
    t = t[sorted(t.columns, reverse=True)].dropna(how="all")
    t.columns = [f"{c:.0%}" for c in t.columns]
    return t.round(3)

if SMOKE_TEST:
    print("SMOKE TEST: random stand-in model on synthetic images. These numbers mean nothing.\n")
for metric in ["recall@1", "uAP", "true-pair similarity", "negative top-1 similarity", "region overlap (IoU)"]:
    print(f"{metric} by crop area\n{table(metric).to_string()}\n")
if stage1_results is not None:
    print("Stage 1 (TorchScript model), for comparison with the first row above:")
    print(stage1_results[["crop area", "recall@1", "uAP"]].round(3).to_string(index=False))
baseline = results[(results.method == f"whole image, reference {REF_SIZES[0]}") & (results.frac == 1.0)]["recall@1"].item()
if baseline < 0.99 and not SMOKE_TEST:
    print("WARNING: whole-image recall@1 at 100% crop should be about 1.0. Check the pipeline.")

# %%
fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
styles = {"whole image": "o-", "exact region": "x:"}
for method in matches:
    r = results[results.method == method]
    style = next((v for k, v in styles.items() if method.startswith(k)), "s--")
    color = f"C{REF_SIZES.index(method_size.get(method, int(method.split()[-1])))}"
    ax[0].plot(r.frac * 100, r["recall@1"], style, color=color, label=method)
    if "uAP" in r and r["uAP"].notna().any():
        ax[1].plot(r.frac * 100, r["uAP"], style, color=color, label=method)
ax[0].set_title("recall@1 by crop size"); ax[1].set_title("µAP by crop size")
ticks = [f * 100 for f in CROP_FRACTIONS]
for a in ax:
    a.set_xscale("log"); a.set_xticks(ticks); a.set_xticklabels([f"{v:g}%" for v in ticks])
    a.invert_xaxis(); a.set_ylim(0, 1.02); a.set_xlabel("crop area (% of the artwork)")
    a.grid(alpha=0.3); a.legend(fontsize=8)
fig.tight_layout(); fig.savefig(WORK_DIR / "methods_by_crop_size.png", dpi=150); plt.show()

# %% [markdown]
# ## 8. Examples
#
# Crops that the whole-image descriptor missed and the regional descriptors found.
# Red is where the crop really came from. Blue is the region of the source that matched best.

# %%
def show_recovered(frac, size=REF_SIZES[-1], n=5):
    whole = matches[f"whole image, reference {REF_SIZES[0]}"]
    name = next(k for k in matches if k.endswith(f"regions, reference {size}"))
    m = keep & ~is_neg & (fracs == frac) & ~whole["correct1"] & matches[name]["correct1"]
    picks = np.flatnonzero(m)[:n]
    if len(picks) == 0:
        print(f"no crops at {frac:.0%} were missed by the whole-image descriptor and found by '{name}'")
        return
    boxes = region_boxes(grid_side[size])
    fig, axes = plt.subplots(len(picks), 2, figsize=(7.5, 3.4 * len(picks)), squeeze=False)
    for ax_row, j in zip(axes, picks):
        q = queries.iloc[j]
        src = Image.open(DATA_DIR / q.path).convert("RGB")
        true_box = (q.x0, q.y0, q.x1, q.y1)
        rb = boxes[matches[name]["true_region"][j]] * [src.width, src.height, src.width, src.height]
        marked, line = src.copy(), max(3, src.width // 150)
        draw = ImageDraw.Draw(marked)
        draw.rectangle([float(v) for v in rb], outline=(0, 90, 255), width=line)
        draw.rectangle(true_box, outline=(255, 0, 0), width=line)
        titles = [f"query ({frac:.0%} crop)",
                  f"source: whole-image sim {whole['true_sim'][j]:.2f}, best region {matches[name]['true_sim'][j]:.2f}"]
        for a, im, title in zip(ax_row, [src.crop(true_box), marked], titles):
            im.thumbnail((500, 500)); a.imshow(im); a.set_title(title, fontsize=9); a.axis("off")
    fig.tight_layout(); fig.savefig(WORK_DIR / f"recovered_{int(frac * 100)}pct.png", dpi=120); plt.show()

show_recovered(CROP_FRACTIONS[-1])
show_recovered(CROP_FRACTIONS[-2])

# %% [markdown]
# ## How to read the results
#
# Compare the four retrieval rows at the small crop sizes.
#
# - **Regions help, a larger reference does not:** dilution is the main problem.
# - **A larger reference helps, regions do not:** scale is the main problem.
# - **Only the combination helps:** both matter.
#
# Then compare the regional rows with the **exact region** rows.
#
# - **Exact region much higher:** the features can match crops when pooled over the right area, and the fixed windows are too coarse. Better region selection is the gap.
# - **Exact region also low:** the features of a region do not match the features of the same content shown as a full image. That gap is what Stage 3 trains on, by pulling a crop's descriptor towards the descriptor pooled from its box in the source.
#
# Check µAP as well as recall@1. If regions raise recall@1 but lower µAP, the regional scores of wrong matches have risen too, and the similarity threshold no longer separates copies from non-copies.
#
# Files written to `WORK_DIR`: `results.csv`, `query_results.csv`, the cached descriptors, and copies of `manifest.csv` and `queries.csv` for later stages.
