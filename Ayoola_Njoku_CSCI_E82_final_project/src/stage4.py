# %% [markdown]
# # Stage 4: verifying a copy with local descriptors. Benchmark and baselines
#
# The question changes here. Stages 1 to 3 asked "which artwork in the collection does this crop come from?" (retrieval).
# This stage asks: **given a query and one candidate original, is the query a copy of it, and where does it sit in the original?** (verification)
#
# Both images are represented by a set of local descriptors and compared on those, instead of one descriptor each.
#
# This notebook builds the test and scores the methods that need no training:
#
# | method | how the pair is compared |
# |---|---|
# | **SSCD global** | one descriptor per image, cosine similarity (the standard) |
# | **SSCD regions** | the query's descriptor against 30 regional descriptors of the candidate (Stage 2's best) |
# | **SSCD local** | every cell of the query's feature grid against every cell of the candidate's, with the released weights |
# | **SSCD local, multi-scale** | the same, with the query described at several sizes and the best one kept |
# | **SIFT** | classical keypoints, ratio test and a geometric check (RANSAC) |
# | **SIFT, mirror check** | the same, trying the query both as given and mirrored, and keeping the better match |
#
# **The pairs**
#
# - A query is a crop of an artwork (100% to 5% of its area) under one of six conditions: clean, lighting effects, a perspective warp, blur with JPEG compression, all three together, or mirrored left to right.
# - A **true pair** is a query with the artwork it was cut from.
# - **False pairs** are the look-alikes a search would return: the query with the most similar *other* artworks in a 10,000-image collection.
#   Half of the queries come from artworks that are not in the collection at all, so every candidate for them is false.
#
# **To run on Kaggle:** attach the same dataset as before, turn on the GPU and Internet, and run all cells.

# %%
import os, io, json, math, time
from pathlib import Path

ON_KAGGLE = Path("/kaggle/working").exists()
SMOKE_TEST = os.environ.get("SMOKE_TEST") == "1"   # tiny local run with a stand-in model, to check the code

DATA_DIR = None            # same image folder as Stage 1; None = everything under /kaggle/input
SPLIT_DIR = None           # folder holding manifest.csv from an earlier stage; None = look for it, rebuild if not found
WORK_DIR = Path("/kaggle/working/stage4") if ON_KAGGLE else Path("work/stage4")

# The split (must match Stage 1)
SEED = 82
N_QUERY_SOURCES = 1000
N_DISTRACTORS = 9000
N_NEGATIVE_SOURCES = 1000
MIN_SHORT_SIDE = 800
DUP_SIM = 0.75
STAGE1_FRACTIONS = [1.0, 0.75, 0.50, 0.25, 0.10, 0.05]     # so the crops here are Stage 1's crops

# The pair benchmark
N_PAIR_SOURCES = 300       # artworks in the collection that queries are cut from, and the same number from outside it
PAIR_FRACTIONS = [1.0, 0.50, 0.25, 0.10, 0.05]
CONDITIONS = ["clean", "lighting", "perspective", "blur", "combined", "flipped"]
N_HARD_NEGATIVES = 3       # look-alike candidates per query
PERSPECTIVE_JITTER = 0.12  # each corner of the crop moves by up to this share of the crop's side

# The methods
QUERY_SIZE = 320
REF_SIZE = 640             # candidate originals are described at this size (Stage 2: the larger reference matters)
INDEX_SIZE = 320           # size used for the search that finds look-alikes, and for the SSCD global baseline
QUERY_SCALES = [320, 224, 160, 112]
REGION_SCALES = [1.0, 0.7, 0.5, 0.3]
REGIONS_PER_SIDE = [1, 2, 3, 4]
SIFT_FEATURES = (500, 1500)            # most keypoints kept in a query and in a candidate
SIFT_RATIO, SIFT_REPROJ = 0.75, 6.0    # Lowe's ratio test; RANSAC tolerance in pixels

EVAL_BATCH = 48
NUM_WORKERS = 4
MODEL_NAME = "sscd_disc_mixup"
MODEL_URL = "https://dl.fbaipublicfiles.com/sscd-copy-detection/" + MODEL_NAME

if SMOKE_TEST:
    WORK_DIR = Path(os.environ.get("SMOKE_WORK", "work/smoke_stage4"))
    N_QUERY_SOURCES, N_DISTRACTORS, N_NEGATIVE_SOURCES, N_PAIR_SOURCES = 10, 30, 10, 6
    MIN_SHORT_SIDE, QUERY_SIZE, REF_SIZE, INDEX_SIZE, QUERY_SCALES = 400, 96, 192, 96, [96, 64]
    EVAL_BATCH, NUM_WORKERS, DUP_SIM = 16, 0, 0.9999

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
from PIL import Image, ImageDraw
from sklearn.metrics import average_precision_score
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

try:
    import cv2
    HAVE_SIFT = hasattr(cv2, "SIFT_create")
except ImportError:
    HAVE_SIFT = False
if not HAVE_SIFT:
    print("OpenCV with SIFT is not available: the SIFT baseline will be skipped")

Image.MAX_IMAGE_PIXELS = 400_000_000
QUAD = getattr(Image, "Transform", Image).QUAD
device = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", device, "| torch", torch.__version__)

config = dict(seed=SEED, n_query=N_QUERY_SOURCES, n_distractors=N_DISTRACTORS, n_negative=N_NEGATIVE_SOURCES,
              min_short_side=MIN_SHORT_SIDE, n_pair_sources=N_PAIR_SOURCES, fractions=PAIR_FRACTIONS,
              conditions=CONDITIONS, hard_negatives=N_HARD_NEGATIVES, jitter=PERSPECTIVE_JITTER,
              query_size=QUERY_SIZE, ref_size=REF_SIZE, index_size=INDEX_SIZE, query_scales=QUERY_SCALES,
              region_scales=REGION_SCALES, regions_per_side=REGIONS_PER_SIDE, sift=[HAVE_SIFT, *SIFT_FEATURES, SIFT_RATIO, SIFT_REPROJ],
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
# ## 1. The split
#
# Taken from an earlier stage's output if it can be found, otherwise rebuilt from the same seed.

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
        inp, stages = Path("/kaggle/input"), ("stage1", "stage2", "stage3")
        places = [Path(f"/kaggle/working/{s}") for s in stages] + [Path(f"work/{s}") for s in stages]
        places += [p for depth in ("*", "*/*", "*/*/*", "*/*/*/*") for s in stages for p in sorted(inp.glob(f"{depth}/{s}"))]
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

split_dir = find_split()
if split_dir is None:
    print("split: earlier output not found, rebuilding from the same seed")
    manifest = rebuild_split()
else:
    print("split: taken from", split_dir)
    manifest = pd.read_csv(split_dir / "manifest.csv")
manifest.to_csv(WORK_DIR / "manifest.csv", index=False)
assert (DATA_DIR / manifest.path[0]).exists(), f"{manifest.path[0]} not found under {DATA_DIR}: set DATA_DIR as in Stage 1"
print(manifest.split.value_counts().to_string())

# %% [markdown]
# ## 2. The queries
#
# Each source artwork gives one crop per size (Stage 1's crops), and each crop is rendered under every condition.
#
# - **lighting:** uneven brightness, a colour cast, a soft shadow and a glare spot.
# - **perspective:** the four corners of the crop are moved independently, as when a detail is photographed at an angle. The surrounding paint fills the frame, so there are no empty borders.
# - **blur:** Gaussian blur followed by JPEG compression.
# - **combined:** all three.
# - **flipped:** the clean crop mirrored left to right, as in a reversed reproduction. Nothing else changes, so this column isolates the mirror.
#   The true location in the original is the same region as for the clean crop.
#
# Every random choice is seeded per query, so the test is identical on every run and for every method.

# %%
def crop_box(w, h, frac, rng):
    s = math.sqrt(frac)
    cw, ch = max(1, round(w * s)), max(1, round(h * s))
    x0 = int(rng.integers(0, w - cw + 1))
    y0 = int(rng.integers(0, h - ch + 1))
    return x0, y0, x0 + cw, y0 + ch

def lighting(img, generator=None):
    """Random lighting effects on an image tensor (3, H, W) in [0, 1] (same function as Stage 3)."""
    _, H, W = img.shape
    ys, xs = torch.linspace(0, 1, H)[:, None], torch.linspace(0, 1, W)[None, :]
    u = lambda a, b: a + (b - a) * torch.rand((), generator=generator).item()
    angle = u(0, 2 * math.pi)
    ramp = (xs - 0.5) * math.cos(angle) + (ys - 0.5) * math.sin(angle)
    img = img * (u(0.85, 1.1) + u(0.2, 0.6) * ramp)                       # uneven brightness
    t = u(-0.12, 0.12)
    img = img * torch.tensor([1 + t, 1.0, 1 - t])[:, None, None]          # colour cast
    if u(0, 1) < 0.6:                                                     # soft shadow
        angle = u(0, 2 * math.pi)
        side = (xs - u(0.2, 0.8)) * math.cos(angle) + (ys - u(0.2, 0.8)) * math.sin(angle)
        img = img * (1 - u(0.3, 0.6) * torch.sigmoid(side / u(0.02, 0.1)))
    if u(0, 1) < 0.6:                                                     # glare spot
        cx, cy, radius = u(0.1, 0.9), u(0.1, 0.9), u(0.08, 0.25)
        spot = u(0.5, 0.95) * torch.exp(-((xs - cx) ** 2 + (ys - cy) ** 2) / (2 * radius ** 2))
        img = 1 - (1 - img.clamp(0, 1)) * (1 - spot)
    return img.clamp(0, 1)

def warp(im, box, generator):
    """Cut a four-cornered region around `box` out of the artwork and stretch it to a square.
    Returns the image tensor and the region's bounding box as fractions of the artwork."""
    W, H = im.size
    x0, y0, x1, y1 = box
    move = lambda side: (torch.rand((), generator=generator).item() * 2 - 1) * PERSPECTIVE_JITTER * side
    corners = [(x0, y0), (x0, y1), (x1, y1), (x1, y0)]                   # upper left, lower left, lower right, upper right
    quad = [(min(max(x + move(x1 - x0), 0), W), min(max(y + move(y1 - y0), 0), H)) for x, y in corners]
    bx0, by0 = math.floor(min(x for x, _ in quad)), math.floor(min(y for _, y in quad))
    bx1, by1 = math.ceil(max(x for x, _ in quad)), math.ceil(max(y for _, y in quad))
    patch = im.crop((bx0, by0, bx1, by1))
    shrink = min(1.0, 1.5 * QUERY_SIZE / max(patch.size))                # shrink first, so the warp does not alias
    if shrink < 1:
        patch = patch.resize((max(8, round(patch.width * shrink)), max(8, round(patch.height * shrink))), Image.BILINEAR)
    sx, sy = patch.width / (bx1 - bx0), patch.height / (by1 - by0)
    data = [v for x, y in quad for v in ((x - bx0) * sx, (y - by0) * sy)]
    out = patch.transform((QUERY_SIZE, QUERY_SIZE), QUAD, data, Image.BILINEAR)
    return TF.to_tensor(out), (bx0 / W, by0 / H, bx1 / W, by1 / H)

def blur_jpeg(img, generator):
    u = lambda a, b: a + (b - a) * torch.rand((), generator=generator).item()
    sigma = u(1.0, 2.5)
    img = TF.gaussian_blur(img, [11, 11], [sigma, sigma])
    buffer = io.BytesIO()
    TF.to_pil_image(img).save(buffer, "JPEG", quality=int(u(30, 60)))
    return TF.to_tensor(Image.open(buffer).convert("RGB"))

def make_query(im, q):
    """Render one query from its source artwork. Returns (image tensor in [0, 1], true box as fractions of the artwork)."""
    g = torch.Generator().manual_seed(int(q.seed))
    box = (q.x0, q.y0, q.x1, q.y1)
    if q.condition in ("perspective", "combined"):
        img, true_box = warp(im, box, g)
    else:
        img = TF.to_tensor(TF.resize(im.crop(box), [QUERY_SIZE, QUERY_SIZE]))
        true_box = (q.x0 / im.width, q.y0 / im.height, q.x1 / im.width, q.y1 / im.height)
    if q.condition in ("lighting", "combined"):
        img = lighting(img, g)
    if q.condition in ("blur", "combined"):
        img = blur_jpeg(img, g)
    if q.condition == "flipped":
        img = img.flip(-1)                                                # mirror left to right
    return img, true_box

inside = manifest.index[manifest.split == "query_source"][:N_PAIR_SOURCES].tolist()      # in the collection
outside = manifest.index[manifest.split == "negative_source"][:N_PAIR_SOURCES].tolist()  # not in the collection
group_sources = inside + outside
rows = []
for group, src in enumerate(group_sources):
    w, h = int(manifest.w[src]), int(manifest.h[src])
    for frac in PAIR_FRACTIONS:
        k = STAGE1_FRACTIONS.index(frac)
        x0, y0, x1, y1 = crop_box(w, h, frac, np.random.default_rng([SEED, int(src), k]))
        for c, condition in enumerate(CONDITIONS):
            rows.append(dict(group=group, source=int(src), in_collection=group < len(inside), frac=frac,
                             condition=condition, x0=x0, y0=y0, x1=x1, y1=y1,
                             seed=SEED * 1_000_003 + int(src) * 100 + k * 10 + c))
queries = pd.DataFrame(rows)
n_per = len(PAIR_FRACTIONS) * len(CONDITIONS)        # queries per source artwork
print(f"{len(queries):,} queries from {len(group_sources)} artworks ({len(inside)} in the collection, {len(outside)} outside)")

example = queries[(queries.group == 0) & (queries.frac == 0.25)]
with Image.open(DATA_DIR / manifest.path[example.source.iloc[0]]) as im:
    im = im.convert("RGB")
    fig, axes = plt.subplots(1, len(example), figsize=(2.7 * len(example), 3))
    for a, (_, q) in zip(axes, example.iterrows()):
        a.imshow(make_query(im, q)[0].permute(1, 2, 0).numpy()); a.set_title(q.condition, fontsize=10); a.axis("off")
fig.suptitle("one 25% crop under each condition", fontsize=10)
fig.tight_layout(); fig.savefig(WORK_DIR / "conditions.png", dpi=120); plt.show()

# %% [markdown]
# ## 3. The model and its local descriptors
#
# SSCD rebuilt from the torchvision-format weights, as in Stages 2 and 3.
# A **local descriptor** is SSCD's final projection applied to one cell of the feature grid instead of to the pooled grid,
# which is how the SSCD paper produces its heatmaps (Appendix E). A 320-pixel query has 100 of them and a 640-pixel candidate has 400.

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

    def cells(self, gp):
        """One descriptor per grid cell: (B, C, G, G) -> (B, G * G, 512), row by row."""
        return self.describe(gp.flatten(2).transpose(1, 2))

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

model = load_sscd()
normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

def to_unit(im, size):
    return TF.to_tensor(TF.resize(im, [size, size]))

def windows(G):
    out = []
    for scale, n in zip(REGION_SCALES, REGIONS_PER_SIDE):
        s = max(1, round(scale * G))
        out.append((s, np.unique(np.round(np.linspace(0, G - s, n)).astype(int))))
    return out

def region_boxes(G):
    return np.array([[x / G, y / G, (x + s) / G, (y + s) / G]
                     for s, pos in windows(G) for y in pos for x in pos], dtype=np.float32)

def region_descriptors(gp):
    """Powered grid (B, C, G, G) -> one descriptor per window, (B, n_regions, 512). The first is the whole image."""
    pooled = []
    for s, pos in windows(gp.shape[-1]):
        means = F.avg_pool2d(gp, s, stride=1)[:, :, pos][:, :, :, pos]
        pooled.append(means.flatten(2).transpose(1, 2))
    return model.describe(torch.cat(pooled, dim=1))

# %% [markdown]
# ## 4. Find the look-alikes
#
# A small search stage supplies the false pairs. The collection (10,000 artworks) is indexed with 30 regional descriptors per image, as in Stage 2.
# Each query's hardest wrong candidates are the artworks that score highest and are neither its source nor a duplicate of its source.

# %%
class WholeImages(Dataset):
    def __init__(self, paths, size):
        self.paths, self.size = list(paths), size
    def __len__(self):
        return len(self.paths)
    def __getitem__(self, i):
        try:
            with Image.open(DATA_DIR / self.paths[i]) as im:
                im.draft("RGB", (self.size * 2, self.size * 2))
                return normalize(to_unit(im.convert("RGB"), self.size)), True
        except Exception:
            return torch.zeros(3, self.size, self.size), False

class QueryGroups(Dataset):
    """All queries of one source artwork at a time, so each large image is decoded once."""
    def __len__(self):
        return len(group_sources)
    def __getitem__(self, g):
        qs = queries.iloc[g * n_per:(g + 1) * n_per]
        try:
            with Image.open(DATA_DIR / manifest.path[group_sources[g]]) as im:
                made = [make_query(im.convert("RGB"), q) for q in qs.itertuples()]
            return torch.stack([normalize(img) for img, _ in made]), torch.tensor([box for _, box in made]), True
        except Exception:
            return torch.zeros(n_per, 3, QUERY_SIZE, QUERY_SIZE), torch.zeros(n_per, 4), False

@torch.no_grad()
def index_images(name, paths):
    cache = WORK_DIR / f"{name}.npz"
    if cache.exists():
        d = np.load(cache)
        return d["reg"], d["ok"]
    regs, oks, t0 = [], [], time.time()
    for b, (x, ok) in enumerate(DataLoader(WholeImages(paths, INDEX_SIZE), batch_size=EVAL_BATCH, num_workers=NUM_WORKERS)):
        regs.append(region_descriptors(model.grid_p(x.to(device))).cpu().numpy().astype(np.float16)); oks.append(ok)
        if b % 40 == 0:
            print(f"  {name}: {min((b + 1) * EVAL_BATCH, len(paths)):,}/{len(paths):,} ({time.time() - t0:.0f}s)")
    reg, ok = np.concatenate(regs), torch.cat(oks).numpy()
    reg[~ok] = 0
    np.savez(cache, reg=reg, ok=ok)
    return reg, ok

@torch.no_grad()
def describe_queries():
    cache = WORK_DIR / "queries.npz"
    if cache.exists():
        d = np.load(cache)
        return d["desc"], d["box"], d["ok"]
    descs, boxes, oks = [], [], []
    for x, box, ok in DataLoader(QueryGroups(), batch_size=2, num_workers=NUM_WORKERS):
        descs.append(model(x.flatten(0, 1).to(device)).cpu()); boxes.append(box.flatten(0, 1))
        oks.append(ok.repeat_interleave(n_per))
    desc, box, ok = torch.cat(descs).numpy(), torch.cat(boxes).numpy(), torch.cat(oks).numpy()
    np.savez(cache, desc=desc, box=box, ok=ok)
    return desc, box, ok

ref_idx = manifest.index[manifest.split.isin(["query_source", "distractor"])].to_numpy()
ref_pos = {int(src): pos for pos, src in enumerate(ref_idx)}
ref_reg, ref_ok = index_images("collection", manifest.path[ref_idx].tolist())
out_reg, out_ok = index_images("outside", manifest.path[outside].tolist())
q_desc, q_true_box, q_ok = describe_queries()
queries[["tx0", "ty0", "tx1", "ty1"]] = q_true_box            # where each query really sits in its source

R = torch.from_numpy(ref_reg.astype(np.float32)).to(device)                   # (n_ref, 30, 512)
R0 = R[:, 0]                                                                  # whole-image descriptors
inside_pos = torch.tensor([ref_pos[s] for s in inside], device=device)
dup = R0[inside_pos] @ R0.T > DUP_SIM                                         # duplicates of each inside source
dup[torch.arange(len(inside)), inside_pos] = True
outside_dup = (torch.from_numpy(out_reg[:, 0].astype(np.float32)).to(device) @ R0.T).max(1).values.cpu().numpy() > DUP_SIM

# a source is unusable if it cannot be read, or if it is "outside" but a duplicate of it sits in the collection
group_ok = np.array([q_ok[g * n_per] for g in range(len(group_sources))])
group_ok[:len(inside)] &= ref_ok[inside_pos.cpu().numpy()]
group_ok[len(inside):] &= out_ok & ~outside_dup
print(f"usable source artworks: {int(group_ok[:len(inside)].sum())} inside, {int(group_ok[len(inside):].sum())} outside")

pair_rows = []
with torch.no_grad():
    Q = torch.from_numpy(q_desc).to(device)
    for start in range(0, len(Q), 128):
        best = (Q[start:start + 128] @ R.flatten(0, 1).T).view(-1, R.shape[0], R.shape[1]).max(dim=2).values
        groups = torch.tensor(queries.group.to_numpy()[start:start + 128], device=device)
        is_inside = groups < len(inside)
        best[is_inside] = best[is_inside].masked_fill(dup[groups[is_inside]], -2)      # never the source or its duplicates
        hard = best.topk(N_HARD_NEGATIVES, dim=1).indices.cpu().numpy()
        for j, qid in enumerate(range(start, start + len(hard))):
            g = int(groups[j])
            if not group_ok[g]:
                continue
            if g < len(inside):
                pair_rows.append((qid, g, group_sources[g], 1))
            pair_rows += [(qid, g, int(ref_idx[p]), 0) for p in hard[j]]
pairs = pd.DataFrame(pair_rows, columns=["query", "group", "ref", "label"])
pairs = pairs.join(queries[["frac", "condition", "in_collection"]], on="query")
# the standard baseline needs nothing more: whole query against whole candidate, both described once
pairs["SSCD global"] = (q_desc[pairs["query"].to_numpy()] * R0.cpu().numpy()[[ref_pos[r] for r in pairs.ref]]).sum(1)
print(f"{len(pairs):,} pairs: {int(pairs.label.sum()):,} true, {int((pairs.label == 0).sum()):,} false")
del R, Q

# %% [markdown]
# ## 5. Comparing two sets of local descriptors
#
# **Score.** For every local descriptor of the query, take its best cosine similarity among the candidate's local descriptors, then average over the query.
# The score is asymmetric on purpose: it asks how much of the *query* can be found in the candidate, so a small detail is not penalized for leaving most of the original unmatched.
#
# **Location.** Each query cell points at its best-matching cell in the candidate. A scale and a shift per axis are fitted to those pointers, ignoring the ones that disagree, which gives a box in the candidate.
# The horizontal scale is allowed to be negative: that is a query whose cells line up with the candidate in mirrored order.
#
# **SIFT** follows the usual recipe: match keypoints with the ratio test, fit an affine map with RANSAC, and use the number of keypoints that agree with it as the score.
# SIFT descriptors change when an image is mirrored, so **SIFT, mirror check** also matches the mirrored query and keeps whichever agrees with more keypoints.
# That is the usual fix, and it is the fair baseline for the flipped condition.

# %%
def local_match(qc, rc):
    """qc: (P, n, d) query cells, rc: (P, m, d) candidate cells. Returns the score, and for every query cell its best similarity and cell."""
    sim, cell = torch.bmm(qc, rc.transpose(1, 2)).max(dim=2)
    return sim.mean(dim=1), sim, cell

def fit_box(sim, cell, n_side, m_side):
    """Box (x0, y0, x1, y1, as fractions of the candidate) that the query's cell matches point to."""
    centre = (np.arange(n_side) + 0.5) / n_side
    qx, qy = np.tile(centre, n_side), np.repeat(centre, n_side)              # query cell centres, row by row
    rx, ry = (cell % m_side + 0.5) / m_side, (cell // m_side + 0.5) / m_side  # matched candidate cell centres
    use = sim >= np.median(sim)
    fit = None
    for _ in range(3):
        if use.sum() < 3 or np.ptp(qx[use]) == 0 or np.ptp(qy[use]) == 0:
            break
        (ax, bx), (ay, by) = np.polyfit(qx[use], rx[use], 1), np.polyfit(qy[use], ry[use], 1)
        fit = (ax, bx, ay, by)
        error = np.maximum(np.abs(ax * qx + bx - rx), np.abs(ay * qy + by - ry))
        use = error <= max(1.0 / m_side, np.median(error))
    if fit is None or fit[0] == 0 or fit[2] <= 0:                           # no consistent layout: box around the matched cells
        return np.array([rx.min() - 0.5 / m_side, ry.min() - 0.5 / m_side, rx.max() + 0.5 / m_side, ry.max() + 0.5 / m_side])
    ax, bx, ay, by = fit                                                    # ax < 0: the query is mirrored in the candidate
    return np.clip([min(bx, ax + bx), by, max(bx, ax + bx), ay + by], 0, 1)

_sift = {}
def sift_features(img, n):
    """Keypoint positions and descriptors of an image tensor (3, H, W) in [0, 1]."""
    if n not in _sift:
        cv2.setNumThreads(1)
        _sift[n] = cv2.SIFT_create(nfeatures=n)
    gray = (TF.rgb_to_grayscale(img)[0].numpy() * 255).astype(np.uint8)
    points, desc = _sift[n].detectAndCompute(gray, None)
    if desc is None or len(points) == 0:
        return np.zeros((0, 2), np.float32), np.zeros((0, 128), np.float32)
    return np.float32([p.pt for p in points]), desc

def sift_match(query, candidate):
    """Number of geometrically consistent keypoint matches, and the box the query maps to in the candidate."""
    (pq, dq), (pr, dr) = query, candidate
    if len(dq) < 3 or len(dr) < 3:
        return 0.0, [np.nan] * 4
    matches = cv2.BFMatcher(cv2.NORM_L2).knnMatch(dq, dr, k=2)
    good = [m[0] for m in matches if len(m) == 2 and m[0].distance < SIFT_RATIO * m[1].distance]
    if len(good) < 3:
        return 0.0, [np.nan] * 4
    src, dst = pq[[m.queryIdx for m in good]], pr[[m.trainIdx for m in good]]
    A, inliers = cv2.estimateAffine2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=SIFT_REPROJ)
    if A is None:
        return 0.0, [np.nan] * 4
    corners = np.float32([[0, 0], [QUERY_SIZE, 0], [QUERY_SIZE, QUERY_SIZE], [0, QUERY_SIZE]]) @ A[:, :2].T + A[:, 2]
    box = np.clip([corners[:, 0].min(), corners[:, 1].min(), corners[:, 0].max(), corners[:, 1].max()], 0, REF_SIZE) / REF_SIZE
    return float(inliers.sum()), box.tolist()

# %% [markdown]
# ## 6. Score every pair
#
# One pass over the source artworks. For each, its queries are rendered again (identically), its candidates are loaded at 640 pixels,
# and every method scores every pair. SIFT runs on the CPU in the data-loading workers.

# %%
group_pairs = {g: p for g, p in pairs.groupby("group")}
group_list = sorted(group_pairs)

class PairGroups(Dataset):
    """One source artwork: its queries, the candidates they are paired with, and the SIFT result for each pair."""
    def __len__(self):
        return len(group_list)
    def __getitem__(self, i):
        g = group_list[i]
        p = group_pairs[g]
        qs = queries.iloc[g * n_per:(g + 1) * n_per]
        with Image.open(DATA_DIR / manifest.path[group_sources[g]]) as im:
            q_img = [make_query(im.convert("RGB"), q)[0] for q in qs.itertuples()]
        ref_ids = np.unique(p.ref.to_numpy())
        r_img = []
        for r in ref_ids:
            try:
                with Image.open(DATA_DIR / manifest.path[r]) as im:
                    im.draft("RGB", (REF_SIZE * 2, REF_SIZE * 2))
                    r_img.append(to_unit(im.convert("RGB"), REF_SIZE))
            except Exception:
                r_img.append(torch.zeros(3, REF_SIZE, REF_SIZE))
        q_local = p["query"].to_numpy() - g * n_per                 # which of the source's queries
        r_local = np.searchsorted(ref_ids, p.ref.to_numpy())        # which of the loaded candidates
        sift, error = np.full((len(p), 10), np.nan, np.float32), ""   # score and box, as given; then the same with the mirror check
        if HAVE_SIFT:
            try:
                fq = [sift_features(x, SIFT_FEATURES[0]) for x in q_img]
                fm = [sift_features(x.flip(-1), SIFT_FEATURES[0]) for x in q_img]      # the mirrored query
                fr = [sift_features(x, SIFT_FEATURES[1]) for x in r_img]
                for row, (a, b) in enumerate(zip(q_local, r_local)):
                    score, box = sift_match(fq[a], fr[b])
                    m_score, m_box = sift_match(fm[a], fr[b])      # the query's frame is the same square, so the box needs no un-mirroring
                    sift[row] = [score, *box, *((m_score, *m_box) if m_score > score else (score, *box))]
            except Exception as e:
                error = repr(e)
        return (torch.stack([normalize(x) for x in q_img]), torch.stack([normalize(x) for x in r_img]),
                torch.from_numpy(q_local), torch.from_numpy(r_local), torch.from_numpy(sift), error)

LOCAL_METHODS = ["SSCD regions", "SSCD local", "SSCD local, multi-scale"]
METHODS = ["SSCD global"] + LOCAL_METHODS + (["SIFT", "SIFT, mirror check"] if HAVE_SIFT else [])

@torch.no_grad()
def score_pairs():
    cache = WORK_DIR / "pair_scores.npz"
    if cache.exists():
        d = np.load(cache)
        return {m: d[f"score {m}"] for m in METHODS[1:]}, {m: d[f"box {m}"] for m in METHODS[1:]}
    scores = {m: np.full(len(pairs), np.nan, np.float32) for m in METHODS[1:]}
    boxes = {m: np.full((len(pairs), 4), np.nan, np.float32) for m in METHODS[1:]}
    errors, t0 = [], time.time()
    loader = DataLoader(PairGroups(), batch_size=None, num_workers=NUM_WORKERS)
    for i, (q, r, qi, ri, sift, error) in enumerate(loader):
        rows = group_pairs[group_list[i]].index.to_numpy()
        true = group_pairs[group_list[i]].label.to_numpy() == 1
        qi, ri = qi.to(device), ri.to(device)

        r_cells, r_regions = [], []
        for part in r.split(16):
            gp = model.grid_p(part.to(device))
            r_cells.append(model.cells(gp)); r_regions.append(region_descriptors(gp))
        r_cells, r_regions, m_side = torch.cat(r_cells), torch.cat(r_regions), gp.shape[-1]

        q = q.to(device)
        per_scale = []
        for size in QUERY_SCALES:
            x = q if size == QUERY_SIZE else F.interpolate(q, size=(size, size), mode="bilinear", antialias=True)
            gp = model.grid_p(x)
            if size == QUERY_SIZE:
                q_global = model.describe(gp.mean(dim=(2, 3)))
            score, sim, cell = local_match(model.cells(gp)[qi], r_cells[ri])
            per_scale.append((score.cpu().numpy(), sim.cpu().numpy(), cell.cpu().numpy(), gp.shape[-1]))

        # the query's single descriptor against the candidate's regions
        region_sim, region = (q_global[qi][:, None, :] * r_regions[ri]).sum(-1).max(dim=1)
        scores["SSCD regions"][rows] = region_sim.cpu().numpy()
        boxes["SSCD regions"][rows[true]] = region_boxes(m_side)[region.cpu().numpy()[true]]

        # local descriptors: the query at its normal size, and the best of several sizes
        single = QUERY_SCALES.index(QUERY_SIZE)
        best_scale = np.stack([s[0] for s in per_scale]).argmax(0)
        scores["SSCD local"][rows] = per_scale[single][0]
        scores["SSCD local, multi-scale"][rows] = np.stack([s[0] for s in per_scale]).max(0)
        for j in np.flatnonzero(true):
            _, sim, cell, n_side = per_scale[single]
            boxes["SSCD local"][rows[j]] = fit_box(sim[j], cell[j], n_side, m_side)
            _, sim, cell, n_side = per_scale[best_scale[j]]
            boxes["SSCD local, multi-scale"][rows[j]] = fit_box(sim[j], cell[j], n_side, m_side)

        if HAVE_SIFT:
            scores["SIFT"][rows], boxes["SIFT"][rows] = sift[:, 0].numpy(), sift[:, 1:5].numpy()
            scores["SIFT, mirror check"][rows], boxes["SIFT, mirror check"][rows] = sift[:, 5].numpy(), sift[:, 6:].numpy()
            if error:
                errors.append(error)
        if i % 50 == 0:
            print(f"  source artworks: {i + 1}/{len(group_list)} ({time.time() - t0:.0f}s)")
    if errors:
        print(f"WARNING: SIFT failed for {len(errors)} source artworks. First error: {errors[0]}")
    np.savez(cache, **{f"score {m}": scores[m] for m in scores}, **{f"box {m}": boxes[m] for m in boxes})
    return scores, boxes

scores, boxes = score_pairs()
for m in METHODS[1:]:
    pairs[m] = scores[m]
pairs.to_csv(WORK_DIR / "pairs.csv", index=False)

# %% [markdown]
# ## 7. Results
#
# - **Average precision:** how well a method's score separates true pairs from look-alikes, for one crop size and condition. 1.0 means every true pair scores above every false one.
# - **Recall at 1% false positives:** the share of true pairs accepted when the threshold lets through 1% of the false pairs.
# - **Location (IoU):** overlap between the predicted box and where the query really came from, for true pairs. SSCD global has no location.
# - **One threshold for everything:** average precision with all crop sizes and conditions pooled, which is what a deployed system with a single threshold would get.

# %%
def recall_at_fpr(score, label, fpr=0.01):
    negatives = np.sort(score[label == 0])[::-1]
    threshold = negatives[min(len(negatives) - 1, int(fpr * len(negatives)))]
    return float((score[label == 1] > threshold).mean())

def box_iou(a, b):
    w = (np.minimum(a[:, 2], b[:, 2]) - np.maximum(a[:, 0], b[:, 0])).clip(min=0)
    h = (np.minimum(a[:, 3], b[:, 3]) - np.maximum(a[:, 1], b[:, 1])).clip(min=0)
    area = lambda x: (x[:, 2] - x[:, 0]).clip(min=0) * (x[:, 3] - x[:, 1]).clip(min=0)
    return w * h / (area(a) + area(b) - w * h).clip(min=1e-9)

true_box = queries[["tx0", "ty0", "tx1", "ty1"]].to_numpy()[pairs["query"].to_numpy()]
label = pairs.label.to_numpy()
iou = {m: np.nan_to_num(box_iou(np.nan_to_num(boxes[m], nan=-1.0), true_box)) for m in METHODS[1:]}   # no box counts as no overlap

rows = []
for m in METHODS:
    score = np.nan_to_num(pairs[m].to_numpy(), nan=-1e9)
    for condition in CONDITIONS:
        for frac in PAIR_FRACTIONS:
            sel = ((pairs.condition == condition) & (pairs.frac == frac)).to_numpy()
            rows.append({"method": m, "condition": condition, "frac": frac,
                         "true pairs": int(label[sel].sum()), "false pairs": int((label[sel] == 0).sum()),
                         "AP": average_precision_score(label[sel], score[sel]),
                         "recall at 1% FP": recall_at_fpr(score[sel], label[sel]),
                         "IoU": iou[m][sel & (label == 1)].mean() if m in iou else np.nan})
    rows.append({"method": m, "condition": "all", "frac": 0.0, "AP": average_precision_score(label, score),
                 "recall at 1% FP": recall_at_fpr(score, label)})
results = pd.DataFrame(rows)
results.to_csv(WORK_DIR / "results.csv", index=False)
per_cell = results[results.condition != "all"]

def by_condition(metric):
    """Rows: methods. Columns: conditions, averaged over crop sizes."""
    return per_cell.pivot_table(index="method", columns="condition", values=metric).reindex(METHODS)[CONDITIONS].round(3)

def by_size(metric, condition):
    t = per_cell[per_cell.condition == condition].pivot(index="method", columns="frac", values=metric).reindex(METHODS)
    t = t[sorted(t.columns, reverse=True)]
    t.columns = [f"{c:.0%}" for c in t.columns]
    return t.round(3)

if SMOKE_TEST:
    print("SMOKE TEST: random stand-in model on synthetic images. These numbers mean nothing.\n")
size = per_cell.iloc[0]
print(f"each crop size and condition: {int(size['true pairs'])} true pairs and {int(size['false pairs'])} false pairs\n")
print("average precision, averaged over crop sizes\n" + by_condition("AP").to_string() + "\n")
print("recall at 1% false positives, averaged over crop sizes\n" + by_condition("recall at 1% FP").to_string() + "\n")
print("location (IoU) for true pairs, averaged over crop sizes\n" + by_condition("IoU").dropna(how="all").to_string() + "\n")
pooled = results[results.condition == "all"].set_index("method").reindex(METHODS)[["AP", "recall at 1% FP"]].round(3)
print("one threshold for everything (all crop sizes and conditions pooled)\n" + pooled.to_string() + "\n")
for condition in CONDITIONS:
    print(f"average precision by crop size, {condition} queries\n{by_size('AP', condition).to_string()}\n")
for condition in ["clean", "combined", "flipped"]:
    print(f"location (IoU) by crop size, {condition} queries\n{by_size('IoU', condition).dropna(how='all').to_string()}\n")

# %%
ticks = [f * 100 for f in PAIR_FRACTIONS]
for metric, methods in [("AP", METHODS), ("IoU", METHODS[1:])]:
    fig, axes = plt.subplots(1, len(CONDITIONS), figsize=(3.6 * len(CONDITIONS), 3.8), sharey=True)
    for a, condition in zip(axes, CONDITIONS):
        for c, m in enumerate(METHODS):
            if m in methods:
                r = per_cell[(per_cell.method == m) & (per_cell.condition == condition)]
                a.plot(r.frac * 100, r[metric], "o-", color=f"C{c}", label=m, markersize=4)
        a.set_xscale("log"); a.set_xticks(ticks); a.set_xticklabels([f"{v:g}%" for v in ticks])
        a.invert_xaxis(); a.set_ylim(0, 1.02); a.set_title(condition); a.grid(alpha=0.3)
        a.set_xlabel("crop area (% of the artwork)")
    axes[0].set_ylabel("average precision" if metric == "AP" else "location (IoU), true pairs"); axes[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(WORK_DIR / f"{metric.lower()}_by_condition.png", dpi=150); plt.show()

# %% [markdown]
# ## 8. Examples
#
# True pairs at a small crop size under the combined condition. Red is where the query really came from; the other boxes are each method's answer.

# %%
def show_examples(frac=0.10, condition="combined", n=4):
    box_methods = [m for m in ["SSCD local, multi-scale", "SIFT"] if m in boxes]
    colors = {"SSCD local, multi-scale": (0, 90, 255), "SIFT": (0, 170, 60)}
    picks = pairs[(pairs.label == 1) & (pairs.frac == frac) & (pairs.condition == condition)].head(n)
    if picks.empty:
        return
    fig, axes = plt.subplots(len(picks), 2, figsize=(7.5, 3.4 * len(picks)), squeeze=False)
    for ax_row, (row, p) in zip(axes, picks.iterrows()):
        q = queries.iloc[p["query"]]
        src = Image.open(DATA_DIR / manifest.path[p.ref]).convert("RGB")
        query_img = make_query(src, q)[0]
        marked, line = src.copy(), max(3, src.width // 150)
        draw = ImageDraw.Draw(marked)
        size = np.array([src.width, src.height, src.width, src.height])
        for m in box_methods:
            if not np.isnan(boxes[m][row]).any():
                x0, y0, x1, y1 = boxes[m][row] * size
                if x1 > x0 and y1 > y0:
                    draw.rectangle([x0, y0, x1, y1], outline=colors[m], width=line)
        draw.rectangle((q[["tx0", "ty0", "tx1", "ty1"]].to_numpy(dtype=float) * size).tolist(), outline=(255, 0, 0), width=line)
        marked.thumbnail((500, 500))
        ax_row[0].imshow(query_img.permute(1, 2, 0).numpy()); ax_row[0].set_title(f"query ({frac:.0%}, {condition})", fontsize=9)
        ax_row[1].imshow(marked)
        ax_row[1].set_title("red: truth" + "".join(f", {'blue' if m.startswith('SSCD') else 'green'}: {m} (IoU {iou[m][row]:.2f})"
                                                  for m in box_methods), fontsize=8)
        for a in ax_row:
            a.axis("off")
    fig.tight_layout(); fig.savefig(WORK_DIR / "examples.png", dpi=120); plt.show()

show_examples()

# %% [markdown]
# ## How to read the results
#
# This table decides whether training local descriptors is worth doing, and what it has to beat.
#
# - **SSCD local against SSCD global and regions:** do untrained local descriptors already separate copies from look-alikes better than pooled ones?
# - **Multi-scale against single-scale:** how much of the local gap is only a scale mismatch that resizing the query removes?
# - **SIFT against all of them:** where SIFT is near 1.0, a learned descriptor has nothing to add. Expect it to be strong on clean crops; the conditions that hurt it most are where training has to earn its place.
# - **The flipped column:** plain SIFT should collapse there and the mirror check should bring it back to its clean score, so compare the SSCD rows with *SIFT, mirror check*.
#   If SSCD local loses accuracy or location against its own clean column, its cells are not mirror-invariant, and that becomes something for training to fix.
# - **The pooled row:** a method can rank well within one crop size and still need a different threshold for each. A learned descriptor that gives comparable scores across sizes and conditions would win here even if it only ties elsewhere.
# - **Location:** the box is what makes a match checkable by a person, and coverage (the box area) is the "how much of the original" number.
#
# Files written to `WORK_DIR`: `results.csv`, `pairs.csv` (every pair with every method's score), `pair_scores.npz` (scores and boxes), and the plots.
