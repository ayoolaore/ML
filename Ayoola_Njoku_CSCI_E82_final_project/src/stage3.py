# %% [markdown]
# # Stage 3: training SSCD to match a crop to the region it came from
#
# Stage 2 found that small crops fail for two reasons that stack: the crop is a small share of the reference descriptor (dilution),
# and SSCD's features of a small area do not match the same content shown magnified (scale).
# Regional descriptors on a 640-pixel reference fix most of it with no training.
# What no untrained method fixed is the feature-scale gap: at a 320-pixel reference, even the descriptor pooled from exactly the right box only reached 0.79 top-1 accuracy at 5% crops.
#
# This notebook fine-tunes SSCD on that gap and tests it where the untrained methods have room to improve:
#
# 1. **The cheap index:** 320-pixel references instead of 640.
# 2. **Smaller crops:** 2% and 1% of the artwork, added to Stage 1's crops.
# 3. **Lighting:** the same crops with a glare spot, a soft shadow, uneven brightness and a colour cast.
#
# **Training:** for each training artwork, the network sees the whole image and random crops of it.
# A crop's descriptor is pulled towards the descriptor pooled from its own box in the whole image's feature grid, and pushed away from other regions of the same image and regions of other images.
# A second term keeps whole-image descriptors close to the released SSCD, so ordinary full-copy matching is not traded away.
#
# **Models compared:** the released SSCD, a model trained on crops, and a model trained on crops with lighting effects.
#
# **To run on Kaggle:** attach the same dataset, turn on the GPU and Internet, then use **Save Version > Save & Run All** so it runs in the background (two training runs of about an hour each, plus evaluation).
# Training only uses the `train` rows of the split, which Stages 1 and 2 never touched.

# %%
import os, json, math, time, copy
from pathlib import Path

ON_KAGGLE = Path("/kaggle/working").exists()
SMOKE_TEST = os.environ.get("SMOKE_TEST") == "1"   # tiny local run with a stand-in model, to check the code

DATA_DIR = None            # same image folder as Stage 1; None = everything under /kaggle/input
SPLIT_DIR = None           # folder holding manifest.csv from Stage 1 or 2; None = look for it, rebuild if not found
WORK_DIR = Path("/kaggle/working/stage3") if ON_KAGGLE else Path("work/stage3")

# The benchmark. The first six crop sizes are Stage 1's crops, unchanged; 2% and 1% are new.
SEED = 82
N_QUERY_SOURCES = 1000
N_DISTRACTORS = 9000
N_NEGATIVE_SOURCES = 1000
CROP_FRACTIONS = [1.0, 0.75, 0.50, 0.25, 0.10, 0.05, 0.02, 0.01]
MIN_SHORT_SIDE = 800
DUP_SIM = 0.75
TOP_K = 10
QUERY_SIZE = 320
REF_SIZES = [320, 640]
REGION_SCALES = [1.0, 0.7, 0.5, 0.3, 0.15]     # window side as a fraction of the image side
REGIONS_PER_SIDE = [1, 2, 3, 4, 7]             # windows per side at each scale
INDEXES = [(320, 1), (320, 4), (640, 4), (640, 5)]   # (reference size, number of scales used) for each index tested

# Training
RUNS = {"trained": dict(lighting=False), "trained + lighting": dict(lighting=True)}
TRAIN_STEPS = 3000
TRAIN_BATCH = 32           # artworks per step
CROPS_PER_IMAGE = 2
TRAIN_REF_SIZE = 320
MIN_TRAIN_FRAC = 0.01      # crops cover between this share of the artwork and all of it (log-uniform)
WHOLE_PROB = 0.1           # share of training "crops" that are the whole artwork
LR = 2e-5
WARMUP_STEPS = 200
TEMPERATURE = 0.05         # as in SSCD
KEEP_WEIGHT = 1.0          # weight of the term that keeps whole-image descriptors close to the released model
TRAINABLE = ["layer2", "layer3", "layer4", "fc"]   # parts of the ResNet that are updated; the rest stay frozen
CHECKPOINT_EVERY = 250

EVAL_BATCH = 48
NUM_WORKERS = 4
MODEL_NAME = "sscd_disc_mixup"
MODEL_URL = "https://dl.fbaipublicfiles.com/sscd-copy-detection/" + MODEL_NAME

if SMOKE_TEST:
    WORK_DIR = Path(os.environ.get("SMOKE_WORK", "work/smoke_stage3"))
    N_QUERY_SOURCES, N_DISTRACTORS, N_NEGATIVE_SOURCES = 10, 30, 10
    MIN_SHORT_SIDE, QUERY_SIZE, REF_SIZES, EVAL_BATCH, NUM_WORKERS = 400, 96, [96, 192], 16, 0
    INDEXES = [(96, 1), (96, 4), (192, 4), (192, 5)]
    TRAIN_STEPS, TRAIN_BATCH, TRAIN_REF_SIZE, WARMUP_STEPS, CHECKPOINT_EVERY = 6, 4, 96, 2, 3
    DUP_SIM = 0.9999

assert REGION_SCALES[0] == 1.0 and len(REGION_SCALES) == len(REGIONS_PER_SIDE)
WORK_DIR.mkdir(parents=True, exist_ok=True)

# %%
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torchvision
import torchvision.transforms.functional as TF
import matplotlib.pyplot as plt
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
from torch.utils.data import Dataset, DataLoader, RandomSampler
from torchvision import transforms
from torchvision.ops import roi_align

Image.MAX_IMAGE_PIXELS = 400_000_000
device = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", device, "| torch", torch.__version__)

config = dict(seed=SEED, n_query=N_QUERY_SOURCES, n_distractors=N_DISTRACTORS, n_negative=N_NEGATIVE_SOURCES,
              fractions=CROP_FRACTIONS, min_short_side=MIN_SHORT_SIDE, query_size=QUERY_SIZE, ref_sizes=REF_SIZES,
              region_scales=REGION_SCALES, regions_per_side=REGIONS_PER_SIDE,
              runs=RUNS, steps=TRAIN_STEPS, batch=TRAIN_BATCH, crops_per_image=CROPS_PER_IMAGE,
              train_ref_size=TRAIN_REF_SIZE, min_train_frac=MIN_TRAIN_FRAC, whole_prob=WHOLE_PROB, lr=LR,
              warmup=WARMUP_STEPS, temperature=TEMPERATURE, keep_weight=KEEP_WEIGHT, trainable=TRAINABLE,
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

def slug(name):
    return name.replace(" + ", "_plus_").replace(" ", "_")

# %% [markdown]
# ## 1. The split and the crops
#
# The split comes from Stage 1 or 2 if their output can be found, and is otherwise rebuilt from the same seed.
# The crops are always derived from the split, so the first six sizes are exactly Stage 1's crops.

# %%
IMG_EXT = {".jpg", ".jpeg", ".png"}

def find_split():
    if (WORK_DIR / "manifest.csv").exists():
        return WORK_DIR
    if SPLIT_DIR is not None:
        places = [Path(SPLIT_DIR)]
    elif SMOKE_TEST:
        places = [Path(os.environ.get("SMOKE_STAGE1", "work/smoke_stage1"))]
    else:
        inp = Path("/kaggle/input")
        places = [Path(f"/kaggle/working/{s}") for s in ("stage1", "stage2")] + [Path("work/stage1"), Path("work/stage2")]
        places += [p for depth in ("*", "*/*", "*/*/*", "*/*/*/*") for s in ("stage1", "stage2")
                   for p in sorted(inp.glob(f"{depth}/{s}"))]
    return next((p for p in places if (p / "manifest.csv").exists()), None)

def rebuild_split():
    """Stage 1's split, from the same seed."""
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
    return manifest

def crop_box(w, h, frac, rng):
    s = math.sqrt(frac)
    cw, ch = max(1, round(w * s)), max(1, round(h * s))
    x0 = int(rng.integers(0, w - cw + 1))
    y0 = int(rng.integers(0, h - ch + 1))
    return x0, y0, x0 + cw, y0 + ch

split_dir = find_split()
if split_dir is None:
    print("split: Stage 1 output not found, rebuilding from the same seed")
    manifest = rebuild_split()
else:
    print("split: taken from", split_dir)
    manifest = pd.read_csv(split_dir / "manifest.csv")
manifest.to_csv(WORK_DIR / "manifest.csv", index=False)

rows = []
for split, is_negative in [("query_source", False), ("negative_source", True)]:
    for src in manifest.index[manifest.split == split]:
        w, h = int(manifest.w[src]), int(manifest.h[src])
        for k, frac in enumerate(CROP_FRACTIONS):
            x0, y0, x1, y1 = crop_box(w, h, frac, np.random.default_rng([SEED, int(src), k]))
            rows.append(dict(source=int(src), path=manifest.path[src], frac=frac, x0=x0, y0=y0, x1=x1, y1=y1,
                             crop_short_px=min(x1 - x0, y1 - y0), is_negative=is_negative))
queries = pd.DataFrame(rows)
queries.to_csv(WORK_DIR / "queries.csv", index=False)

n_frac = len(CROP_FRACTIONS)
train_paths = manifest.path[manifest.split == "train"].tolist()
assert len(queries) == (N_QUERY_SOURCES + N_NEGATIVE_SOURCES) * n_frac, "the split does not match the settings above"
assert (DATA_DIR / manifest.path[0]).exists(), f"{manifest.path[0]} not found under {DATA_DIR}: set DATA_DIR as in Stage 1"
assert len(train_paths) >= TRAIN_BATCH, "no training images left in the split"
print(manifest.split.value_counts().to_string())
print(f"{len(queries):,} queries")
print(queries.groupby("frac").crop_short_px.median().rename("median crop short side (px)").to_string())

# %% [markdown]
# ## 2. The model
#
# SSCD rebuilt from the torchvision-format weights, as in Stage 2 (where it was checked against the TorchScript model):
# a ResNet-50, GeM pooling with p = 3, a linear layer to 512 dimensions and L2 normalization.

# %%
class SSCD(torch.nn.Module):
    """SSCD's ResNet written out in three steps: feature grid -> pooled features -> descriptor."""
    def __init__(self, net, p=3.0):
        super().__init__()
        self.net, self.p, self.amp = net, p, False

    def grid_p(self, x):
        """Feature grid raised to the power p, shape (B, C, G, G). The mean of any region of it is that region's GeM pool."""
        n = self.net
        with torch.autocast(device_type=x.device.type, enabled=self.amp and x.is_cuda):
            x = n.maxpool(n.relu(n.bn1(n.conv1(x))))
            x = n.layer4(n.layer3(n.layer2(n.layer1(x))))
        return x.float().clamp(min=1e-6).pow(self.p)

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

def load_sscd():
    if SMOKE_TEST:
        torch.manual_seed(0)
        return SSCD(torchvision.models.resnet18(weights=None, num_classes=512)).to(device).eval()
    state = torch.load(fetch(f"{MODEL_NAME}.torchvision.pt"), map_location="cpu")
    state = state.get("state_dict", state)
    state = {k.removeprefix("backbone."): v for k, v in state.items()}
    net = torchvision.models.resnet50(weights=None, num_classes=512)
    net.load_state_dict(state)
    return SSCD(net).to(device).eval()

sscd = load_sscd()
for p in sscd.parameters():
    p.requires_grad_(False)

normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

def to_unit(im, size):
    """PIL image -> (3, size, size) tensor in [0, 1]."""
    return TF.to_tensor(TF.resize(im, [size, size]))

# %% [markdown]
# ## 3. Lighting effects
#
# A photo of a detail in a gallery rarely has even light. This function adds, at random:
# uneven brightness across the frame, a warm or cool colour cast, a soft-edged shadow and a glare spot.
#
# It is used in two places: on the **test** crops (with a fixed seed per crop, so every model sees the same images),
# and on the **training** crops of the "trained + lighting" run (with fresh random draws).
# These are synthetic effects. They show whether a model can ignore this kind of change, not how it does on real photographs.

# %%
def lighting(img, generator=None):
    """Apply random lighting effects to an image tensor (3, H, W) in [0, 1]."""
    _, H, W = img.shape
    ys, xs = torch.linspace(0, 1, H)[:, None], torch.linspace(0, 1, W)[None, :]
    u = lambda a, b: a + (b - a) * torch.rand((), generator=generator).item()
    # uneven brightness: a ramp across a random direction
    angle = u(0, 2 * math.pi)
    ramp = (xs - 0.5) * math.cos(angle) + (ys - 0.5) * math.sin(angle)
    img = img * (u(0.85, 1.1) + u(0.2, 0.6) * ramp)
    # colour cast: warm or cool light
    t = u(-0.12, 0.12)
    img = img * torch.tensor([1 + t, 1.0, 1 - t])[:, None, None]
    # soft shadow: darken one side of a random line
    if u(0, 1) < 0.6:
        angle = u(0, 2 * math.pi)
        side = (xs - u(0.2, 0.8)) * math.cos(angle) + (ys - u(0.2, 0.8)) * math.sin(angle)
        img = img * (1 - u(0.3, 0.6) * torch.sigmoid(side / u(0.02, 0.1)))
    # glare: a bright soft spot
    if u(0, 1) < 0.6:
        cx, cy, radius = u(0.1, 0.9), u(0.1, 0.9), u(0.08, 0.25)
        spot = u(0.5, 0.95) * torch.exp(-((xs - cx) ** 2 + (ys - cy) ** 2) / (2 * radius ** 2))
        img = 1 - (1 - img.clamp(0, 1)) * (1 - spot)
    return img.clamp(0, 1)

def test_lighting(img, query_row):
    return lighting(img, torch.Generator().manual_seed(SEED * 100_003 + int(query_row)))

show = queries[(queries.frac == 0.25) & ~queries.is_negative].head(6)
fig, axes = plt.subplots(2, len(show), figsize=(2.6 * len(show), 5.4), squeeze=False)
for col, (row, q) in enumerate(show.iterrows()):
    crop = to_unit(Image.open(DATA_DIR / q.path).convert("RGB").crop((q.x0, q.y0, q.x1, q.y1)), QUERY_SIZE)
    for a, im, title in zip(axes[:, col], [crop, test_lighting(crop, row)], ["clean crop", "with lighting effects"]):
        a.imshow(im.permute(1, 2, 0).numpy()); a.set_title(title, fontsize=9); a.axis("off")
fig.tight_layout(); fig.savefig(WORK_DIR / "lighting_examples.png", dpi=120); plt.show()

# %% [markdown]
# ## 4. The benchmark
#
# Same matching and scoring as Stage 2. Each model is tested with four indexes:
#
# - **1 descriptor, reference 320:** standard SSCD matching (Stage 1).
# - **30 regions, reference 320:** the cheap regional index.
# - **30 regions, reference 640:** Stage 2's best untrained method. It costs four times the compute per reference image.
# - **79 regions, reference 640:** the same with a finer window scale, so the untrained baseline gets a fair chance at 2% and 1% crops.
#
# Duplicate artworks and unusable queries are decided once, with the released SSCD, so every model is scored against the same ground truth.

# %%
def windows(G, n_scales=None):
    """For each scale: (window side in grid cells, start positions along one axis)."""
    out = []
    for scale, n in list(zip(REGION_SCALES, REGIONS_PER_SIDE))[:n_scales]:
        s = max(1, round(scale * G))
        out.append((s, np.unique(np.round(np.linspace(0, G - s, n)).astype(int))))
    return out

def n_regions(G, n_scales=None):
    return sum(len(pos) ** 2 for _, pos in windows(G, n_scales))

def region_descriptors(model, gp):
    """Powered grid (B, C, G, G) -> one descriptor per window, (B, n_regions, 512)."""
    pooled = []
    for s, pos in windows(gp.shape[-1]):
        means = F.avg_pool2d(gp, s, stride=1)[:, :, pos][:, :, :, pos]     # mean over each s x s window
        pooled.append(means.flatten(2).transpose(1, 2))
    return model.describe(torch.cat(pooled, dim=1))

grid_side, index_names = {}, {}
with torch.no_grad():
    for size in REF_SIZES:
        grid_side[size] = sscd.grid_p(torch.zeros(1, 3, size, size, device=device)).shape[-1]
for size, n_scales in INDEXES:
    n = n_regions(grid_side[size], n_scales)
    index_names[(size, n_scales)] = f"{n} regions, reference {size}" if n > 1 else f"1 descriptor, reference {size}"
print("indexes:", list(index_names.values()))

class WholeImages(Dataset):
    """Each image once, resized to every size in `sizes`."""
    def __init__(self, paths, sizes):
        self.paths, self.sizes = list(paths), list(sizes)
    def __len__(self):
        return len(self.paths)
    def __getitem__(self, i):
        try:
            with Image.open(DATA_DIR / self.paths[i]) as im:
                im.draft("RGB", (max(self.sizes) * 2, max(self.sizes) * 2))    # faster decode of big JPEGs
                im = im.convert("RGB")
                return [normalize(to_unit(im, s)) for s in self.sizes], True
        except Exception:
            return [torch.zeros(3, s, s) for s in self.sizes], False

class CropGroups(Dataset):
    """All crops of one source image at a time: first every crop size clean, then the same crops with lighting effects."""
    def __init__(self, paths, boxes):
        self.paths, self.boxes = list(paths), boxes
    def __len__(self):
        return len(self.paths)
    def __getitem__(self, i):
        try:
            with Image.open(DATA_DIR / self.paths[i]) as im:
                im = im.convert("RGB")
                clean = [to_unit(im.crop(tuple(int(v) for v in b)), QUERY_SIZE) for b in self.boxes[i]]
            lit = [test_lighting(c, i * n_frac + k) for k, c in enumerate(clean)]
            return torch.stack([normalize(c) for c in clean + lit]), True
        except Exception:
            return torch.zeros(2 * n_frac, 3, QUERY_SIZE, QUERY_SIZE), False

@torch.no_grad()
def extract_whole(model, name, paths, sizes):
    """Regional descriptors of whole images: ({size: (N, n_regions, 512) float16}, ok)."""
    cache = WORK_DIR / f"{name}.npz"
    if cache.exists():
        d = np.load(cache)
        return {s: d[f"reg{s}"] for s in sizes}, d["ok"]
    loader = DataLoader(WholeImages(paths, sizes), batch_size=EVAL_BATCH, num_workers=NUM_WORKERS)
    regs, oks, t0 = {s: [] for s in sizes}, [], time.time()
    for b, (xs, ok) in enumerate(loader):
        for s, x in zip(sizes, xs):
            regs[s].append(region_descriptors(model, model.grid_p(x.to(device))).cpu().numpy().astype(np.float16))
        oks.append(ok)
        if b % 40 == 0:
            print(f"  {name}: {min((b + 1) * EVAL_BATCH, len(paths)):,}/{len(paths):,} ({time.time() - t0:.0f}s)")
    regs, ok = {s: np.concatenate(regs[s]) for s in sizes}, torch.cat(oks).numpy()
    for s in sizes:
        regs[s][~ok] = 0              # an unreadable image gets zero vectors, so it matches nothing
    np.savez(cache, ok=ok, **{f"reg{s}": regs[s] for s in sizes})
    return regs, ok

@torch.no_grad()
def extract_queries(model, name):
    """Descriptors of every query crop: ({"clean": (n_queries, 512), "lighting": ...}, ok)."""
    cache = WORK_DIR / f"{name}.npz"
    if cache.exists():
        d = np.load(cache)
        return {"clean": d["clean"], "lighting": d["lighting"]}, d["ok"]
    boxes = queries[["x0", "y0", "x1", "y1"]].to_numpy().reshape(-1, n_frac, 4)
    per_batch = max(1, EVAL_BATCH // (2 * n_frac))
    loader = DataLoader(CropGroups(queries.path.to_numpy()[::n_frac], boxes), batch_size=per_batch, num_workers=NUM_WORKERS)
    descs, oks, t0 = [], [], time.time()
    for b, (x, ok) in enumerate(loader):
        descs.append(model(x.flatten(0, 1).to(device)).view(len(x), 2, n_frac, -1).cpu())
        oks.append(ok.repeat_interleave(n_frac))
        if b % 80 == 0:
            print(f"  {name}: {min((b + 1) * per_batch, len(loader.dataset)):,}/{len(loader.dataset):,} source images ({time.time() - t0:.0f}s)")
    desc, ok = torch.cat(descs).numpy(), torch.cat(oks).numpy()
    out = {"clean": desc[:, 0].reshape(-1, desc.shape[-1]), "lighting": desc[:, 1].reshape(-1, desc.shape[-1])}
    for d in out.values():
        d[~ok] = 0
    np.savez(cache, ok=ok, **out)
    return out, ok

ref_idx = manifest.index[manifest.split.isin(["query_source", "distractor"])].to_numpy()
ref_paths = manifest.path[ref_idx].tolist()
ref_pos = {int(src): pos for pos, src in enumerate(ref_idx)}      # manifest row -> reference position
is_neg = queries.is_negative.to_numpy()
src_pos = np.array([ref_pos.get(int(s), -1) for s in queries.source])       # -1 for "no match" crops
src_pos_t = torch.from_numpy(src_pos.clip(min=0)).to(device)
fracs = queries.frac.to_numpy()

@torch.no_grad()
def match(Q, R, chunk=128):
    """Q: (n_queries, 512), R: (n_ref, n_regions, 512). A query's score against an image is its best region."""
    n_ref, n_reg, d = R.shape
    flat = R.reshape(-1, d)
    out = {k: [] for k in ["top1_score", "correct1", "true_sim"]}
    for start in range(0, len(Q), chunk):
        sl = slice(start, start + chunk)
        best = (Q[sl] @ flat.T).view(-1, n_ref, n_reg).max(dim=2).values
        top_s, top_i = best.max(dim=1)
        same = torch.zeros_like(best, dtype=torch.bool)                 # source artwork or a duplicate of it
        pos = dup_row[sl] >= 0
        same[pos] = dup[dup_row[sl][pos]]
        out["top1_score"].append(top_s)
        out["correct1"].append(same.gather(1, top_i[:, None])[:, 0])
        out["true_sim"].append(best.gather(1, src_pos_t[sl, None])[:, 0])
    out = {k: torch.cat(v).cpu().numpy() for k, v in out.items()}
    out["true_sim"] = np.where(is_neg, np.nan, out["true_sim"])
    return out

def micro_ap(scores, correct, n_pos):
    order = np.argsort(-scores)
    c = correct[order]
    precision = np.cumsum(c) / np.arange(1, len(c) + 1)
    return float((precision * c).sum() / n_pos)

result_rows = []

def score(model_name, refs, q):
    """Match every query set against every index and add the metrics to result_rows."""
    for (size, n_scales), index in index_names.items():
        R = torch.from_numpy(refs[size][:, :n_regions(grid_side[size], n_scales)].astype(np.float32)).to(device)
        for condition, desc in q.items():
            m = match(torch.from_numpy(desc).to(device), R)
            for frac in CROP_FRACTIONS:
                sel = keep & (fracs == frac)
                pos, neg = sel & ~is_neg, sel & is_neg
                result_rows.append({
                    "model": model_name, "index": index, "queries": condition, "frac": frac,
                    "recall@1": m["correct1"][pos].mean(),
                    "uAP": micro_ap(m["top1_score"][sel], (m["correct1"] & ~is_neg)[sel], pos.sum()),
                    "true-pair similarity": float(np.nanmean(m["true_sim"][pos])),
                    "negative top-1 similarity": m["top1_score"][neg].mean() if neg.any() else np.nan})
        del R
    pd.DataFrame(result_rows).to_csv(WORK_DIR / "results.csv", index=False)

def table(metric, condition, models=None, fractions=None):
    r = pd.DataFrame(result_rows)
    r = r[(r.queries == condition) & r.model.isin(models or r.model.unique())]
    t = r.pivot(index=["index", "model"], columns="frac", values=metric)
    t = t.reindex([(i, m) for i in index_names.values() for m in r.model.unique()])
    t = t[[c for c in sorted(t.columns, reverse=True) if fractions is None or c in fractions]]
    t.columns = [f"{c:.0%}" for c in t.columns]
    return t.round(3)

# %% [markdown]
# ## 5. Check that one training step runs
#
# The training code is defined here and run for a single step before anything slow starts, so a mistake or a memory problem shows up in the first minute.
#
# For each artwork in a batch:
#
# - the **reference view** is the whole image at 320 pixels, as it would sit in the index;
# - each **crop** covers between 1% and 100% of the artwork and is resized to 320 pixels, as a query would be;
# - the **region** is a box in the reference that contains the crop and is up to 1.5 times its side, like the fixed windows used at test time;
# - the **decoy** is a box of the same size elsewhere in the same artwork.
#
# The loss asks each crop to pick its own region out of all regions and decoys in the batch, and each region to pick its own crop.

# %%
def rand(a=0.0, b=1.0):
    return a + (b - a) * torch.rand(()).item()

def box_iou1(a, b):
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return w * h / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h)

def sample_boxes():
    """Crop box, the region containing it, and a decoy region. All as fractions of the image (x0, y0, x1, y1)."""
    if rand() < WHOLE_PROB:
        whole = [0.0, 0.0, 1.0, 1.0]
        return whole, whole, whole, False
    frac = math.exp(rand(math.log(MIN_TRAIN_FRAC), 0.0))
    aspect = math.exp(rand(-0.3, 0.3))
    cw, ch = min(1.0, math.sqrt(frac * aspect)), min(1.0, math.sqrt(frac / aspect))
    x0, y0 = rand(0, 1 - cw), rand(0, 1 - ch)
    crop = [x0, y0, x0 + cw, y0 + ch]
    grow = rand(1.0, 1.5)
    rw, rh = min(1.0, cw * grow), min(1.0, ch * grow)
    rx = rand(max(0.0, crop[2] - rw), min(crop[0], 1 - rw))
    ry = rand(max(0.0, crop[3] - rh), min(crop[1], 1 - rh))
    region = [rx, ry, rx + rw, ry + rh]
    for _ in range(8):
        dx, dy = rand(0, 1 - rw), rand(0, 1 - rh)
        decoy = [dx, dy, dx + rw, dy + rh]
        if box_iou1(region, decoy) < 0.25:
            return crop, region, decoy, True
    return crop, region, region, False

class TrainSet(Dataset):
    def __init__(self, paths, lighting_on):
        self.paths, self.lighting_on = list(paths), lighting_on
    def __len__(self):
        return len(self.paths)
    def __getitem__(self, i):
        im = None
        for attempt in range(5):                      # skip unreadable files
            try:
                with Image.open(DATA_DIR / self.paths[(i + attempt) % len(self.paths)]) as f:
                    f.draft("RGB", (1280, 1280))
                    im = f.convert("RGB")
                break
            except Exception:
                continue
        if im is None:
            im = Image.new("RGB", (64, 64))
        W, H = im.size
        crops, regions, decoys, decoy_ok = [], [], [], []
        for _ in range(CROPS_PER_IMAGE):
            crop, region, decoy, ok = sample_boxes()
            x0, y0 = min(int(crop[0] * W), W - 8), min(int(crop[1] * H), H - 8)
            x1, y1 = min(W, max(round(crop[2] * W), x0 + 8)), min(H, max(round(crop[3] * H), y0 + 8))
            view = to_unit(im.crop((max(x0, 0), max(y0, 0), x1, y1)), QUERY_SIZE)
            if self.lighting_on and rand() < 0.8:
                view = lighting(view)
            crops.append(normalize(view)); regions.append(region); decoys.append(decoy); decoy_ok.append(ok)
        return (normalize(to_unit(im, TRAIN_REF_SIZE)), torch.stack(crops), torch.tensor(regions),
                torch.tensor(decoys), torch.tensor(decoy_ok))

def training_loss(model, batch):
    ref, crops, regions, decoys, decoy_ok = [t.to(device) for t in batch]
    B, K = crops.shape[:2]
    gp = model.grid_p(ref)
    image = torch.arange(B, device=device).repeat_interleave(K)        # which artwork each crop belongs to

    def pooled(boxes):                                                 # (B, K, 4) -> (B * K, 512)
        rois = torch.cat([image[:, None].float(), boxes.flatten(0, 1).float() * gp.shape[-1]], dim=1)
        return model.describe(roi_align(gp, rois, output_size=1, aligned=True).flatten(1))

    region, decoy = pooled(regions), pooled(decoys)
    q = model(crops.flatten(0, 1))

    same = image[:, None] == image[None, :]
    own = torch.eye(B * K, dtype=torch.bool, device=device)
    hide_region = same & ~own                                          # other crops of the same artwork may overlap
    hide_decoy = same & ~(own & decoy_ok.flatten()[:, None])           # only a crop's own valid decoy counts
    target = torch.arange(B * K, device=device)
    crop_to_region = torch.cat([(q @ region.T).masked_fill(hide_region, float("-inf")),
                                (q @ decoy.T).masked_fill(hide_decoy, float("-inf"))], dim=1)
    region_to_crop = (region @ q.T).masked_fill(hide_region, float("-inf"))
    match_loss = (F.cross_entropy(crop_to_region / TEMPERATURE, target)
                  + F.cross_entropy(region_to_crop / TEMPERATURE, target)) / 2
    with torch.no_grad():
        released = sscd(ref)
    keep_loss = (1 - (model.describe(gp.mean(dim=(2, 3))) * released).sum(1)).mean()
    ok = decoy_ok.flatten()
    stats = dict(match=match_loss.item(), keep=keep_loss.item(), crop_region_sim=(q * region).sum(1).mean().item(),
                 crop_decoy_sim=(q * decoy).sum(1)[ok].mean().item() if ok.any() else float("nan"))
    return match_loss + KEEP_WEIGHT * keep_loss, stats

def new_student():
    model = copy.deepcopy(sscd)
    for name, p in model.net.named_parameters():
        p.requires_grad_(name.split(".")[0] in TRAINABLE)
    model.amp = True
    return model.eval()        # eval mode keeps the batch-norm statistics of the released model

student = new_student()
if device == "cuda":
    torch.cuda.reset_peak_memory_stats()
torch.manual_seed(SEED)
batch = next(iter(DataLoader(TrainSet(train_paths, True), batch_size=TRAIN_BATCH, shuffle=True)))
loss, stats = training_loss(student, batch)
loss.backward()
print("one training step ran. loss", round(loss.item(), 3), {k: round(v, 3) for k, v in stats.items()})
if device == "cuda":
    print(f"peak GPU memory: {torch.cuda.max_memory_allocated() / 2**30:.1f} GB (lower TRAIN_BATCH if this is close to the limit)")
del student, batch, loss
if device == "cuda":
    torch.cuda.empty_cache()

# %% [markdown]
# ## 6. Baseline: the released SSCD on the extended benchmark
#
# The 100% to 5% columns with clean queries should be close to Stage 2. The 2% and 1% columns and the lighting table are new.

# %%
refs, ref_ok = extract_whole(sscd, "sscd_ref", ref_paths, REF_SIZES)
q_sscd, q_ok = extract_queries(sscd, "sscd_queries")

# duplicates and valid queries, decided once with the released model
R0 = torch.from_numpy(refs[REF_SIZES[0]][:, 0].astype(np.float32)).to(device)
qs_pos = np.array([ref_pos[int(s)] for s in manifest.index[manifest.split == "query_source"]])
dup = (R0[qs_pos] @ R0.T > DUP_SIM)
dup[torch.arange(len(qs_pos)), torch.from_numpy(qs_pos).to(device)] = True
row_of = np.full(len(ref_idx), -1)
row_of[qs_pos] = np.arange(len(qs_pos))
dup_row = torch.from_numpy(np.where(is_neg, -1, row_of[src_pos.clip(min=0)])).to(device)   # row of `dup` per query

neg_idx = manifest.index[manifest.split == "negative_source"].to_numpy()
neg_reg, neg_ok = extract_whole(sscd, "sscd_neg_full", manifest.path[neg_idx].tolist(), REF_SIZES[:1])
neg_max = (torch.from_numpy(neg_reg[REF_SIZES[0]][:, 0].astype(np.float32)).to(device) @ R0.T).max(1).values.cpu().numpy()
bad_neg = set(neg_idx[(neg_max > DUP_SIM) | ~neg_ok].tolist())
bad_src = set(int(ref_idx[p]) for p in qs_pos if not ref_ok[p])
keep = q_ok & ~queries.source.isin(bad_neg | bad_src).to_numpy()
print(f"duplicates: {int((dup.sum(1) > 1).sum())} of {len(qs_pos)} query sources have one in the reference set; "
      f"dropped {len(bad_neg)} negative sources and {len(bad_src)} unreadable query sources")
del R0, neg_reg

score("SSCD", refs, q_sscd)
del refs
if SMOKE_TEST:
    print("SMOKE TEST: random stand-in model on synthetic images. These numbers mean nothing.\n")
for condition in ["clean", "lighting"]:
    for metric in ["recall@1", "uAP"]:
        print(f"{metric}, {condition} queries\n{table(metric, condition).to_string()}\n")

# %% [markdown]
# ## 7. Train
#
# Each run starts from the released weights. Checkpoints are written during training, so a run that is interrupted in the same session continues where it stopped.

# %%
def train(run, lighting_on):
    final, ckpt_path, log_path = (WORK_DIR / f"{slug(run)}{ext}" for ext in (".pt", ".ckpt", "_log.csv"))
    model = new_student()
    if final.exists():
        model.load_state_dict(torch.load(final, map_location=device))
        print(f"{run}: loaded finished model from {final}")
        return model
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=1e-4)
    lr_at = lambda s: (s + 1) / WARMUP_STEPS if s < WARMUP_STEPS else \
        0.5 * (1 + math.cos(math.pi * (s - WARMUP_STEPS) / max(1, TRAIN_STEPS - WARMUP_STEPS)))
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda")
    step, log = 0, []
    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"]); opt.load_state_dict(ckpt["opt"]); scaler.load_state_dict(ckpt["scaler"])
        step, log = ckpt["step"], ckpt["log"]
        print(f"{run}: continuing from step {step}")
    print(f"{run}: training {sum(p.numel() for p in params) / 1e6:.1f}M parameters for {TRAIN_STEPS} steps "
          f"on {len(train_paths):,} artworks (lighting effects {'on' if lighting_on else 'off'})")
    torch.manual_seed(SEED + step)
    data = TrainSet(train_paths, lighting_on)
    loader = DataLoader(data, batch_size=TRAIN_BATCH, num_workers=NUM_WORKERS, drop_last=True,
                        sampler=RandomSampler(data, replacement=True, num_samples=(TRAIN_STEPS - step) * TRAIN_BATCH))
    t0, recent = time.time(), []
    for batch in loader:
        for group in opt.param_groups:
            group["lr"] = LR * lr_at(step)
        loss, stats = training_loss(model, batch)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt); scaler.update()
        step += 1
        recent.append(stats)
        if step % 50 == 0 or step == TRAIN_STEPS:
            row = {"step": step, **{k: float(v) for k, v in pd.DataFrame(recent).mean().items()}}
            log.append(row); recent = []
            print(f"  step {step:5d}/{TRAIN_STEPS}  " + "  ".join(f"{k} {v:.3f}" for k, v in row.items() if k != "step")
                  + f"  ({time.time() - t0:.0f}s)")
        if step % CHECKPOINT_EVERY == 0 and step < TRAIN_STEPS:
            torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), scaler=scaler.state_dict(),
                            step=step, log=log), ckpt_path)
    torch.save(model.state_dict(), final)
    pd.DataFrame(log).to_csv(log_path, index=False)
    ckpt_path.unlink(missing_ok=True)
    return model

def layer_change(model):
    """How far each part of the network moved from the released weights (relative change of its weights)."""
    old, rows = dict(sscd.net.named_parameters()), {}
    for name, p in model.net.named_parameters():
        part = "stem" if name.split(".")[0] in ("conv1", "bn1") else name.split(".")[0]
        d, n = rows.get(part, (0.0, 0.0))
        rows[part] = (d + (p.detach() - old[name]).pow(2).sum().item(), n + old[name].pow(2).sum().item())
    return {part: math.sqrt(d / n) for part, (d, n) in rows.items()}

changes = {}
for run, options in RUNS.items():
    model = train(run, options["lighting"])
    changes[run] = layer_change(model)
    model.amp = False                      # evaluate in full precision, like the baseline
    refs, _ = extract_whole(model, f"{slug(run)}_ref", ref_paths, REF_SIZES)
    q_run, _ = extract_queries(model, f"{slug(run)}_queries")
    score(run, refs, q_run)
    del refs, model
    if device == "cuda":
        torch.cuda.empty_cache()
    for f in WORK_DIR.glob(f"{slug(run)}_ref.npz"):
        f.unlink()                         # large, and only needed for scoring

# %%
logs = {run: pd.read_csv(WORK_DIR / f"{slug(run)}_log.csv") for run in RUNS if (WORK_DIR / f"{slug(run)}_log.csv").exists()}
if logs:
    fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
    for run, log in logs.items():
        ax[0].plot(log.step, log.match, label=run)
        ax[1].plot(log.step, log.keep, label=run)
        ax[2].plot(log.step, log.crop_region_sim, label=f"{run}: crop vs its region")
        ax[2].plot(log.step, log.crop_decoy_sim, "--", label=f"{run}: crop vs decoy")
    for a, title in zip(ax, ["matching loss", "distance from released SSCD (whole images)", "cosine similarity"]):
        a.set_title(title); a.set_xlabel("step"); a.grid(alpha=0.3); a.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(WORK_DIR / "training.png", dpi=150); plt.show()

print("relative change of the weights in each part of the network (0 = frozen)")
print(pd.DataFrame(changes).round(4).to_string())

# %% [markdown]
# ## 8. Results
#
# Each block of rows is one index; within it, the released SSCD and the trained models.
# Training helps where a trained row beats the SSCD row of the same block.
# The strongest claim available is a trained row in a cheap block matching the SSCD row of a more expensive block.

# %%
if SMOKE_TEST:
    print("SMOKE TEST: random stand-in model on synthetic images. These numbers mean nothing.\n")
for condition in ["clean", "lighting"]:
    for metric in ["recall@1", "uAP"]:
        print(f"{metric}, {condition} queries\n{table(metric, condition).to_string()}\n")

results = pd.DataFrame(result_rows)
models = list(results.model.unique())
styles = ["o-", "s--", "^:"]
ticks = [f * 100 for f in CROP_FRACTIONS]
for condition in ["clean", "lighting"]:
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.8))
    for a, metric in zip(ax, ["recall@1", "uAP"]):
        for c, index in enumerate(index_names.values()):
            for model_name, style in zip(models, styles):
                r = results[(results.queries == condition) & (results["index"] == index) & (results.model == model_name)]
                a.plot(r.frac * 100, r[metric], style, color=f"C{c}", label=f"{model_name}: {index}")
        a.set_xscale("log"); a.set_xticks(ticks); a.set_xticklabels([f"{v:g}%" for v in ticks])
        a.invert_xaxis(); a.set_ylim(0, 1.02); a.set_xlabel("crop area (% of the artwork)")
        a.set_title(f"{'µAP' if metric == 'uAP' else metric}, {condition} queries"); a.grid(alpha=0.3)
    ax[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(WORK_DIR / f"results_{condition}.png", dpi=150); plt.show()

# %% [markdown]
# ## How to read the results
#
# - **Cheap index (30 regions, reference 320):** does a trained row reach what the released SSCD gets with a 640-pixel reference? This is the feature-scale gap Stage 2 identified.
# - **Small crops (2% and 1%):** does training help where the untrained regional methods run out?
# - **Lighting table:** compare each model's lighting numbers with its own clean numbers. A model that ignores lighting loses little. "trained + lighting" against "trained" shows what the lighting augmentations add.
# - **Large crops (100% to 25%):** nothing should get worse. If it does, the model traded full-copy matching for crop matching, and `KEEP_WEIGHT` should go up.
# - **The 640-pixel rows for trained models:** the models were trained with 320-pixel references, so these show whether what they learned carries over to a larger reference.
#
# Files written to `WORK_DIR`: `results.csv`, the trained weights (`trained.pt`, `trained_plus_lighting.pt`), training logs, and the plots.
