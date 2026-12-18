# %% [markdown]
# # Stage 5: training the local descriptors
#
# Stage 4 compared a query and a candidate original on sets of local descriptors taken from the released SSCD, which was never trained to produce them.
# Its result: without lighting effects the untrained descriptors are already near the ceiling. The gap is **lighting on small crops** (10% and 5% of the artwork),
# where pooled regions decide better than local cells and SIFT is the most robust.
#
# This notebook does three things.
#
# 1. **A control that needs no training.** Score a pair on the best-matching half of the query's cells only. If that closes the lighting gap, the fix is the score, not the descriptors.
# 2. **Train the local descriptors** with a dense matching loss: every cell of a query has to pick out the cell of its original that shows the same paint,
#    among all other cells of that original and all cells of the other artworks in the batch. Queries are cropped, warped, lit, blurred and mirrored during training.
# 3. **Score everything on the Stage 4 benchmark**, with two conditions added: mirrored crops and a strong perspective warp.
#
# The numbers to beat, from Stage 4 (combined condition unless stated):
#
# | what | best untrained | method |
# |---|---|---|
# | average precision, 10% crops | 0.912 | SSCD regions |
# | average precision, 5% crops | 0.719 | SIFT |
# | recall at 1% false positives, one threshold for everything | 0.883 | SIFT |
# | location (IoU), averaged over crop sizes | 0.772 | SIFT |
#
# **To run on Kaggle:** attach the same dataset as before, turn on the GPU and Internet, and use Save Version > Save & Run All. Nothing from earlier stages is needed.

# %%
import os, io, json, math, time, copy
from pathlib import Path

ON_KAGGLE = Path("/kaggle/working").exists()
SMOKE_TEST = os.environ.get("SMOKE_TEST") == "1"   # tiny local run with a stand-in model, to check the code

DATA_DIR = None            # same image folder as Stage 1; None = everything under /kaggle/input
SPLIT_DIR = None           # folder holding manifest.csv from an earlier stage; None = look for it, rebuild if not found
WORK_DIR = Path("/kaggle/working/stage5") if ON_KAGGLE else Path("work/stage5")

# The split (must match Stage 1)
SEED = 82
N_QUERY_SOURCES = 1000
N_DISTRACTORS = 9000
N_NEGATIVE_SOURCES = 1000
MIN_SHORT_SIDE = 800
DUP_SIM = 0.75
STAGE1_FRACTIONS = [1.0, 0.75, 0.50, 0.25, 0.10, 0.05]     # so the crops here are Stage 1's crops

# The pair benchmark (Stage 4's, plus two conditions)
N_PAIR_SOURCES = 300       # artworks in the collection that queries are cut from, and the same number from outside it
PAIR_FRACTIONS = [1.0, 0.50, 0.25, 0.10, 0.05]
STAGE4_CONDITIONS = ["clean", "lighting", "perspective", "blur", "combined"]
CONDITIONS = STAGE4_CONDITIONS + ["flipped", "strong perspective"]
N_HARD_NEGATIVES = 3       # look-alike candidates per query
PERSPECTIVE_JITTER = 0.12  # each corner of the crop moves by up to this share of the crop's side
STRONG_JITTER = 0.30       # the same, for the strong perspective condition

# The methods
QUERY_SIZE = 320
REF_SIZE = 640             # candidate originals are described at this size
INDEX_SIZE = 320           # size used for the search that finds look-alikes, and for the SSCD global baseline
QUERY_SCALES = [320, 224, 160, 112]
REGION_SCALES = [1.0, 0.7, 0.5, 0.3]
REGIONS_PER_SIDE = [1, 2, 3, 4]
BEST_SHARE = 0.5           # the control: score a pair on this share of the query's cells, the best-matching ones
RF_CENTRES = True          # a cell's position is the centre of its receptive field (section 5); False = the middle of its 32-pixel block, as in Stage 4
SIFT_FEATURES = (500, 1500)            # most keypoints kept in a query and in a candidate
SIFT_RATIO, SIFT_REPROJ = 0.75, 6.0    # Lowe's ratio test; RANSAC tolerance in pixels

# Training. Remove the second run to halve the training time.
RUNS = {"trained": dict(lighting=True), "trained (no lighting)": dict(lighting=False)}
TRAIN_STEPS = 2500
TRAIN_BATCH = 16           # pairs (query, original) per step; the originals are 640 pixels, so this is what fills the GPU
MIN_TRAIN_FRAC = 0.03      # training queries cover between this share of the artwork and all of it (log-uniform)
WHOLE_PROB = 0.1           # share of training queries that are the whole artwork
WARP_PROB, TRAIN_JITTER = 0.5, 0.30    # perspective: how often, and the largest corner movement
LIGHT_PROB, BLUR_PROB, FLIP_PROB = 0.7, 0.3, 0.25
SAME_FOLDER_PROB = 0.5     # share of batches drawn from one folder of the dataset (one style in WikiArt), so the other artworks are more alike
LR = 2e-5
WARMUP_STEPS = 200
TEMPERATURE = 0.07
KEEP_WEIGHT = 1.0          # weight of the term that keeps whole-image descriptors close to the released model
TRAINABLE = ["layer2", "layer3", "layer4", "fc"]   # parts of the ResNet that are updated; the rest stay frozen
CHECKPOINT_EVERY = 250

EVAL_BATCH = 48
NUM_WORKERS = 4
STRIDE = 32                # pixels per cell of the feature grid
MODEL_NAME = "sscd_disc_mixup"
MODEL_URL = "https://dl.fbaipublicfiles.com/sscd-copy-detection/" + MODEL_NAME

if SMOKE_TEST:
    WORK_DIR = Path(os.environ.get("SMOKE_WORK", "work/smoke_stage5"))
    N_QUERY_SOURCES, N_DISTRACTORS, N_NEGATIVE_SOURCES, N_PAIR_SOURCES = 10, 30, 10, 6
    MIN_SHORT_SIDE, QUERY_SIZE, REF_SIZE, INDEX_SIZE, QUERY_SCALES = 400, 96, 192, 96, [96, 64]
    EVAL_BATCH, NUM_WORKERS, DUP_SIM = 16, 0, 0.9999
    TRAIN_STEPS, TRAIN_BATCH, WARMUP_STEPS, CHECKPOINT_EVERY = int(os.environ.get("SMOKE_STEPS", 6)), 4, 2, 3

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
    print("OpenCV with SIFT is not available: the SIFT baselines will be skipped")

Image.MAX_IMAGE_PIXELS = 400_000_000
QUAD = getattr(Image, "Transform", Image).QUAD
device = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", device, "| torch", torch.__version__)

config = dict(seed=SEED, n_query=N_QUERY_SOURCES, n_distractors=N_DISTRACTORS, n_negative=N_NEGATIVE_SOURCES,
              min_short_side=MIN_SHORT_SIDE, n_pair_sources=N_PAIR_SOURCES, fractions=PAIR_FRACTIONS,
              conditions=CONDITIONS, hard_negatives=N_HARD_NEGATIVES, jitter=[PERSPECTIVE_JITTER, STRONG_JITTER],
              query_size=QUERY_SIZE, ref_size=REF_SIZE, index_size=INDEX_SIZE, query_scales=QUERY_SCALES,
              region_scales=REGION_SCALES, regions_per_side=REGIONS_PER_SIDE, best_share=BEST_SHARE, rf_centres=RF_CENTRES,
              sift=[HAVE_SIFT, *SIFT_FEATURES, SIFT_RATIO, SIFT_REPROJ],
              runs=RUNS, steps=TRAIN_STEPS, batch=TRAIN_BATCH, min_train_frac=MIN_TRAIN_FRAC, whole_prob=WHOLE_PROB,
              augment=[WARP_PROB, TRAIN_JITTER, LIGHT_PROB, BLUR_PROB, FLIP_PROB, SAME_FOLDER_PROB], lr=LR, warmup=WARMUP_STEPS,
              temperature=TEMPERATURE, keep_weight=KEEP_WEIGHT, trainable=TRAINABLE,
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
    return "".join(c if c.isalnum() else "_" for c in name).strip("_")

# %% [markdown]
# ## 1. The split
#
# Taken from an earlier stage's output if it can be found, otherwise rebuilt from the same seed.
# The artworks used for training are the ones no test ever touches: not query sources, not in the collection, not outside sources.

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
        inp, stages = Path("/kaggle/input"), ("stage1", "stage2", "stage3", "stage4")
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
train_paths = manifest.path[manifest.split == "train"].tolist()
assert len(train_paths) >= TRAIN_BATCH, "no training images left in the split"

# %% [markdown]
# ## 2. The queries
#
# Stage 4's queries, unchanged, so its tables can be checked against this notebook's: one crop per size, rendered under every condition.
#
# - **lighting:** uneven brightness, a colour cast, a soft shadow and a glare spot.
# - **perspective:** the four corners of the crop are moved independently by up to 12% of its side.
# - **blur:** Gaussian blur followed by JPEG compression.
# - **combined:** all three.
# - **flipped:** the clean crop mirrored left to right.
# - **strong perspective:** the corners move by up to 30%. New here, because the 12% warp did not separate the methods in Stage 4.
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
    """Random lighting effects on an image tensor (3, H, W) in [0, 1] (same function as Stages 3 and 4)."""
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

def quad_cut(im, quad, size):
    """Cut the four-cornered region `quad` out of the artwork and stretch it to a square of `size` pixels.
    `quad` holds pixel positions of the upper left, lower left, lower right and upper right corners.
    Returns the image tensor and the region's bounding box as fractions of the artwork."""
    W, H = im.size
    bx0, by0 = math.floor(min(x for x, _ in quad)), math.floor(min(y for _, y in quad))
    bx1, by1 = math.ceil(max(x for x, _ in quad)), math.ceil(max(y for _, y in quad))
    bx0, by0 = max(0, min(bx0, W - 2)), max(0, min(by0, H - 2))
    bx1, by1 = min(W, max(bx1, bx0 + 2)), min(H, max(by1, by0 + 2))
    patch = im.crop((bx0, by0, bx1, by1))
    shrink = min(1.0, 1.5 * size / max(patch.size))                      # shrink first, so the warp does not alias
    if shrink < 1:
        patch = patch.resize((max(8, round(patch.width * shrink)), max(8, round(patch.height * shrink))), Image.BILINEAR)
    sx, sy = patch.width / (bx1 - bx0), patch.height / (by1 - by0)
    data = [v for x, y in quad for v in ((x - bx0) * sx, (y - by0) * sy)]
    out = patch.transform((size, size), QUAD, data, Image.BILINEAR)
    return TF.to_tensor(out), (bx0 / W, by0 / H, bx1 / W, by1 / H)

def warp(im, box, generator, jitter):
    """A crop whose four corners have each been moved by up to `jitter` of the crop's side."""
    W, H = im.size
    x0, y0, x1, y1 = box
    move = lambda side: (torch.rand((), generator=generator).item() * 2 - 1) * jitter * side
    corners = [(x0, y0), (x0, y1), (x1, y1), (x1, y0)]                   # upper left, lower left, lower right, upper right
    quad = [(min(max(x + move(x1 - x0), 0), W), min(max(y + move(y1 - y0), 0), H)) for x, y in corners]
    return quad_cut(im, quad, QUERY_SIZE)

def blur_jpeg(img, generator=None):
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
    if q.condition in ("perspective", "combined", "strong perspective"):
        img, true_box = warp(im, box, g, STRONG_JITTER if q.condition == "strong perspective" else PERSPECTIVE_JITTER)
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
# SSCD rebuilt from the torchvision-format weights. A **local descriptor** is SSCD's final projection applied to one cell of the feature grid instead of to the pooled grid.
# A 320-pixel query has 100 of them and a 640-pixel candidate has 400. Training changes the weights but not this definition.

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

sscd = load_sscd()
for p in sscd.parameters():
    p.requires_grad_(False)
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

def region_descriptors(model, gp):
    """Powered grid (B, C, G, G) -> one descriptor per window, (B, n_regions, 512). The first is the whole image."""
    pooled = []
    for s, pos in windows(gp.shape[-1]):
        means = F.avg_pool2d(gp, s, stride=1)[:, :, pos][:, :, :, pos]
        pooled.append(means.flatten(2).transpose(1, 2))
    return model.describe(torch.cat(pooled, dim=1))

# %% [markdown]
# ## 4. Find the look-alikes
#
# As in Stage 4: the released SSCD searches the collection (10,000 artworks, 30 regional descriptors each), and each query's false pairs are the
# highest-scoring artworks that are neither its source nor a duplicate of its source.
# The same pairs are used for every method, trained or not. That is also how the pieces would be used together: the released model finds candidates, the local descriptors check them.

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
        regs.append(region_descriptors(sscd, sscd.grid_p(x.to(device))).cpu().numpy().astype(np.float16)); oks.append(ok)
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
        descs.append(sscd(x.flatten(0, 1).to(device)).cpu()); boxes.append(box.flatten(0, 1))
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
# **Score.** For every local descriptor of the query, take its best cosine similarity among the candidate's local descriptors, then average over the query (Stage 4).
#
# **The control: best half.** The same, but averaged over only the best-matching half of the query's cells.
# A glare spot or a shadow ruins some cells and leaves others intact; this score ignores the ruined ones. It needs no training.
#
# **Location.** Each query cell points at its best-matching cell in the candidate. A scale and a shift per axis are fitted to those pointers,
# ignoring the ones that disagree, which gives a box in the candidate. The horizontal scale may be negative (a mirrored query).
#
# **Where a cell looks.** Stage 4 placed each cell at the middle of its 32-pixel block. That is not where a ResNet cell looks:
# with the padding torchvision uses, the receptive field of cell *i* is centred on pixel 32 *i*, the block's corner, half a cell up and to the left.
# The offset is the same in pixels for a 320-pixel query and a 640-pixel candidate, so it does not cancel when the two are at different scales.
# This notebook uses the receptive-field centre, both for the box and for the training targets, and section 8 measures what the change is worth.
#
# **SIFT** is as in Stage 4, with and without the mirror check.

# %%
def cell_centres(n_side, size, rf=None):
    """Position of each cell of a feature grid along one side of the image, as a fraction of that side."""
    rf = RF_CENTRES if rf is None else rf
    return (np.arange(n_side) * STRIDE + 0.5) / size if rf else (np.arange(n_side) + 0.5) / n_side

def local_match(qc, rc):
    """qc: (P, n, d) query cells, rc: (P, m, d) candidate cells. Returns the score, and for every query cell its best similarity and cell."""
    sim, cell = torch.bmm(qc, rc.transpose(1, 2)).max(dim=2)
    return sim.mean(dim=1), sim, cell

def best_half(sim):
    """(P, n) best similarity of every query cell -> mean of the best-matching share of the cells."""
    return sim.topk(max(1, math.ceil(BEST_SHARE * sim.shape[1])), dim=1).values.mean(dim=1)

def fit_box(sim, cell, q_centre, r_centre):
    """Box (x0, y0, x1, y1, as fractions of the candidate) that the query's cell matches point to.
    q_centre, r_centre: positions of the query's and the candidate's cells along one side."""
    n_side, m_side = len(q_centre), len(r_centre)
    qx, qy = np.tile(q_centre, n_side), np.repeat(q_centre, n_side)          # query cells, row by row
    rx, ry = r_centre[cell % m_side], r_centre[cell // m_side]               # the candidate cells they matched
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
        cx, cy = cell % m_side, cell // m_side
        return np.array([cx.min(), cy.min(), cx.max() + 1, cy.max() + 1]) / m_side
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
# ## 6. Scoring and reporting
#
# One pass over the source artworks scores every pair with every model given to it. For each artwork its queries are rendered again (identically),
# its candidates are loaded at 640 pixels, and each model produces four scores per pair: regions, local, local multi-scale, and local best half
# (multi-scale, on the best-matching half of the cells).
#
# - **Average precision:** how well a score separates true pairs from look-alikes, for one crop size and condition.
# - **Recall at 1% false positives:** the share of true pairs accepted when the threshold lets through 1% of the false pairs.
# - **Location (IoU):** overlap between the predicted box and where the query really came from, for true pairs.
# - **One threshold for everything:** the same two numbers with all crop sizes and conditions pooled.

# %%
group_pairs = {g: p for g, p in pairs.groupby("group")}
group_list = sorted(group_pairs)
KINDS = ["regions", "local", "local, multi-scale", "local, best half"]
SIFT_METHODS = ["SIFT", "SIFT, mirror check"] if HAVE_SIFT else []

class PairGroups(Dataset):
    """One source artwork: its queries, the candidates they are paired with, and (if asked) the SIFT result for each pair."""
    def __init__(self, with_sift):
        self.with_sift = with_sift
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
        if self.with_sift:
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

@torch.no_grad()
def score_pairs(models, cache_name, with_sift=False, block_centres=False):
    """models: {prefix: model}. Returns {method: score per pair} and {method: box per pair}; methods are named prefix + kind.
    block_centres: also fit the 'local' box with Stage 4's cell positions, to measure what the receptive-field centres change."""
    cache = WORK_DIR / f"{cache_name}.npz"
    if cache.exists():
        d = np.load(cache)
        return ({k[6:]: d[k] for k in d.files if k.startswith("score ")}, {k[4:]: d[k] for k in d.files if k.startswith("box ")})
    with_sift = with_sift and HAVE_SIFT
    names = [prefix + kind for prefix in models for kind in KINDS] + (SIFT_METHODS if with_sift else [])
    scores = {m: np.full(len(pairs), np.nan, np.float32) for m in names}
    boxes = {m: np.full((len(pairs), 4), np.nan, np.float32) for m in names}
    if block_centres:
        boxes.update({prefix + "local (block centres)": np.full((len(pairs), 4), np.nan, np.float32) for prefix in models})
    errors, t0 = [], time.time()
    single = QUERY_SCALES.index(QUERY_SIZE)
    for i, (q, r, qi, ri, sift, error) in enumerate(DataLoader(PairGroups(with_sift), batch_size=None, num_workers=NUM_WORKERS)):
        rows = group_pairs[group_list[i]].index.to_numpy()
        true = np.flatnonzero(group_pairs[group_list[i]].label.to_numpy() == 1)
        q, qi, ri = q.to(device), qi.to(device), ri.to(device)
        for prefix, model in models.items():
            r_cells, r_regions = [], []
            for part in r.split(16):
                gp = model.grid_p(part.to(device))
                r_cells.append(model.cells(gp)); r_regions.append(region_descriptors(model, gp))
            r_cells, r_regions, m_side = torch.cat(r_cells), torch.cat(r_regions), gp.shape[-1]

            per_scale = []          # for every query size: score, best-half score, per-cell similarity, per-cell match, grid side
            for size in QUERY_SCALES:
                x = q if size == QUERY_SIZE else F.interpolate(q, size=(size, size), mode="bilinear", antialias=True)
                gp = model.grid_p(x)
                if size == QUERY_SIZE:
                    q_global = model.describe(gp.mean(dim=(2, 3)))
                score, sim, cell = local_match(model.cells(gp)[qi], r_cells[ri])
                per_scale.append((score.cpu().numpy(), best_half(sim).cpu().numpy(), sim.cpu().numpy(), cell.cpu().numpy(), gp.shape[-1]))

            # the query's single descriptor against the candidate's regions
            region_sim, region = (q_global[qi][:, None, :] * r_regions[ri]).sum(-1).max(dim=1)
            scores[prefix + "regions"][rows] = region_sim.cpu().numpy()
            boxes[prefix + "regions"][rows[true]] = region_boxes(m_side)[region.cpu().numpy()[true]]

            # local descriptors: the query at its normal size, the best of several sizes, and the best half of the cells
            means, halves = np.stack([s[0] for s in per_scale]), np.stack([s[1] for s in per_scale])
            scores[prefix + "local"][rows] = means[single]
            scores[prefix + "local, multi-scale"][rows] = means.max(0)
            scores[prefix + "local, best half"][rows] = halves.max(0)
            def box_at(scale, j, rf=None):
                _, _, sim, cell, n_side = per_scale[scale]
                return fit_box(sim[j], cell[j], cell_centres(n_side, QUERY_SCALES[scale], rf), cell_centres(m_side, REF_SIZE, rf))
            for j in true:
                boxes[prefix + "local"][rows[j]] = box_at(single, j)
                boxes[prefix + "local, multi-scale"][rows[j]] = box_at(means[:, j].argmax(), j)
                boxes[prefix + "local, best half"][rows[j]] = box_at(halves[:, j].argmax(), j)
                if block_centres:
                    boxes[prefix + "local (block centres)"][rows[j]] = box_at(single, j, rf=False)

        if with_sift:
            scores["SIFT"][rows], boxes["SIFT"][rows] = sift[:, 0].numpy(), sift[:, 1:5].numpy()
            scores["SIFT, mirror check"][rows], boxes["SIFT, mirror check"][rows] = sift[:, 5].numpy(), sift[:, 6:].numpy()
            if error:
                errors.append(error)
        if i % 50 == 0:
            print(f"  {cache_name}: source artworks {i + 1}/{len(group_list)} ({time.time() - t0:.0f}s)")
    if errors:
        print(f"WARNING: SIFT failed for {len(errors)} source artworks. First error: {errors[0]}")
    np.savez(cache, **{f"score {m}": scores[m] for m in scores}, **{f"box {m}": boxes[m] for m in boxes})
    return scores, boxes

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
POOLS = {"all": CONDITIONS, "Stage 4's five": STAGE4_CONDITIONS}       # condition sets that share one threshold
boxes, iou, result_rows = {}, {}, []

def add_methods(new_scores, new_boxes):
    """Add methods to the pair table and score them: one row per method, condition and crop size, plus the pooled rows."""
    for m, b in new_boxes.items():
        boxes[m] = b
        iou[m] = np.nan_to_num(box_iou(np.nan_to_num(b, nan=-1.0), true_box))      # no box counts as no overlap
    for m, s in new_scores.items():
        pairs[m] = s
        score = np.nan_to_num(np.asarray(s, dtype=np.float64), nan=-1e9)
        for condition in CONDITIONS:
            for frac in PAIR_FRACTIONS:
                sel = ((pairs.condition == condition) & (pairs.frac == frac)).to_numpy()
                result_rows.append({"method": m, "condition": condition, "frac": frac,
                                    "true pairs": int(label[sel].sum()), "false pairs": int((label[sel] == 0).sum()),
                                    "AP": average_precision_score(label[sel], score[sel]),
                                    "recall at 1% FP": recall_at_fpr(score[sel], label[sel]),
                                    "IoU": iou[m][sel & (label == 1)].mean() if m in iou else np.nan})
        for pool, conditions in POOLS.items():
            sel = pairs.condition.isin(conditions).to_numpy()
            result_rows.append({"method": m, "condition": f"pooled: {pool}", "frac": 0.0,
                                "AP": average_precision_score(label[sel], score[sel]),
                                "recall at 1% FP": recall_at_fpr(score[sel], label[sel])})

def results():
    return pd.DataFrame(result_rows)

def by_condition(metric, methods, conditions=None):
    """Rows: methods. Columns: conditions, averaged over crop sizes."""
    r = results()
    r = r[~r.condition.str.startswith("pooled")]
    return r.pivot_table(index="method", columns="condition", values=metric).reindex(methods)[conditions or CONDITIONS].dropna(how="all").round(3)

def by_size(metric, condition, methods):
    r = results()
    t = r[r.condition == condition].pivot(index="method", columns="frac", values=metric).reindex(methods)
    t = t[sorted(t.columns, reverse=True)]
    t.columns = [f"{c:.0%}" for c in t.columns]
    return t.dropna(how="all").round(3)

def pooled(methods):
    r = results()
    r = r[r.condition.str.startswith("pooled")]
    t = r.pivot(index="method", columns="condition", values=["AP", "recall at 1% FP"]).reindex(methods)
    t.columns = [f"{metric}, {pool[8:]}" for metric, pool in t.columns]
    return t.round(3)

def iou_mean(method, condition, frac=None):
    sel = (pairs.condition == condition).to_numpy() & (label == 1)
    if frac is not None:
        sel &= (pairs.frac == frac).to_numpy()
    return float(iou[method][sel].mean())

# %% [markdown]
# ## 7. Check that one training step runs
#
# The training code is defined here and run for a single step before anything slow starts, so a mistake or a memory problem shows up in the first minutes.
#
# **A training pair** is one artwork seen twice:
#
# - the **original**, whole, at 640 pixels, as a candidate would be;
# - a **query**: a region covering 3% to 100% of the artwork, half of the time with its corners moved (perspective), then lighting effects, blur and JPEG,
#   and a mirror, each with some probability. It is rendered at one of the four query sizes, so the descriptors are trained at every scale the multi-scale score uses.
#
# Because the query is made here, the position of every one of its cells in the original is known exactly.
#
# **The loss.** Each query cell is compared with every cell of every original in the batch. The cells of its own original that lie under it are the right answers;
# the cells next to those are left out, because they show nearly the same paint; everything else is wrong: the rest of the same artwork (which teaches *where*)
# and all cells of the other artworks (which teaches *which artwork*). Half of the batches come from a single folder of the dataset, so the other artworks are of the same style.
#
# **The keep term** holds the whole-image descriptor of each original close to the released model's, so that the model is still SSCD for whole images.
#
# What is printed during training: `true score` and `false score` are the test-time score (mean best match over the query's cells) against the query's own original
# and against another artwork in the batch; `located` is the share of query cells whose best match in their own original is a right answer.

# %%
def rand(a=0.0, b=1.0):
    return a + (b - a) * torch.rand(()).item()

def sample_quad():
    """Corners of a training query in its artwork, as fractions of the artwork: upper left, lower left, lower right, upper right."""
    if rand() < WHOLE_PROB:
        x0, y0, cw, ch = 0.0, 0.0, 1.0, 1.0
    else:
        frac, aspect = math.exp(rand(math.log(MIN_TRAIN_FRAC), 0.0)), math.exp(rand(-0.2, 0.2))
        cw, ch = min(1.0, math.sqrt(frac * aspect)), min(1.0, math.sqrt(frac / aspect))
        x0, y0 = rand(0, 1 - cw), rand(0, 1 - ch)
    quad = [[x0, y0], [x0, y0 + ch], [x0 + cw, y0 + ch], [x0 + cw, y0]]
    if rand() < WARP_PROB:
        j = rand(0, TRAIN_JITTER)
        quad = [[min(max(x + rand(-j, j) * cw, 0.0), 1.0), min(max(y + rand(-j, j) * ch, 0.0), 1.0)] for x, y in quad]
    return quad

def query_targets(quad, flipped, size):
    """Where every cell of a query of `size` pixels looks in the artwork: (cells, 2) fractions (x, y), row by row.
    The quad is stretched to the square exactly as quad_cut does it (bilinear in the four corners)."""
    c = torch.tensor(cell_centres(math.ceil(size / STRIDE), size), dtype=torch.float32)
    v, u = torch.meshgrid(c, c, indexing="ij")
    u, v = u.flatten()[:, None], v.flatten()[:, None]
    if flipped:
        u = 1 - u
    ul, ll, lr, ur = torch.tensor(quad, dtype=torch.float32)
    return ul * (1 - u) * (1 - v) + ur * u * (1 - v) + ll * (1 - u) * v + lr * u * v

class TrainBatches(Dataset):
    """Every item is a whole training batch: queries of one size, their originals, and where every query cell lies in its original."""
    def __init__(self, paths, lighting_on, steps):
        self.paths, self.lighting_on, self.steps = list(paths), lighting_on, steps
        folders = {}
        for i, p in enumerate(self.paths):
            folders.setdefault(str(Path(p).parent), []).append(i)
        self.folders = [v for v in folders.values() if len(v) >= TRAIN_BATCH]
        self.weights = torch.tensor([float(len(v)) for v in self.folders])
    def __len__(self):
        return self.steps
    def load(self, i, pixels):
        for attempt in range(5):                      # skip unreadable files
            try:
                with Image.open(DATA_DIR / self.paths[(i + attempt) % len(self.paths)]) as f:
                    f.draft("RGB", (pixels, pixels))
                    return f.convert("RGB")
            except Exception:
                continue
        return Image.new("RGB", (64, 64))
    def __getitem__(self, step, size=None):
        size = size or QUERY_SCALES[int(torch.randint(len(QUERY_SCALES), ()))]
        if self.folders and rand() < SAME_FOLDER_PROB:
            pool = self.folders[int(torch.multinomial(self.weights, 1))]
            picks = [pool[j] for j in torch.randperm(len(pool))[:TRAIN_BATCH].tolist()]
        else:
            picks = torch.randperm(len(self.paths))[:TRAIN_BATCH].tolist()
        qs, refs, targets, halves = [], [], [], []
        for i in picks:
            quad = sample_quad()
            xs, ys = [x for x, _ in quad], [y for _, y in quad]
            extent = (max(max(xs) - min(xs), 1e-3), max(max(ys) - min(ys), 1e-3))
            im = self.load(i, int(min(4000, max(REF_SIZE, size / min(extent)))))     # decode only as large as the query needs
            W, H = im.size
            q, _ = quad_cut(im, [(x * W, y * H) for x, y in quad], size)
            if self.lighting_on and rand() < LIGHT_PROB:
                q = lighting(q)
            if rand() < BLUR_PROB:
                q = blur_jpeg(q)
            flipped = rand() < FLIP_PROB
            if flipped:
                q = q.flip(-1)
            qs.append(normalize(q)); refs.append(normalize(to_unit(im, REF_SIZE)))
            targets.append(query_targets(quad, flipped, size))
            halves.append([0.5 * e * REF_SIZE / size for e in extent])     # half the width and height of one query cell, in cells of the original
        return torch.stack(qs), torch.stack(refs), torch.stack(targets), torch.tensor(halves)

def dense_loss(model, batch):
    q, ref, target, half = [t.to(device) for t in batch]
    B = len(q)
    gp = model.grid_p(ref)
    m_side = gp.shape[-1]
    r_cells = model.cells(gp)                                          # (B, m, 512)
    q_cells = model.cells(model.grid_p(q))                             # (B, n, 512)

    centre = torch.tensor(cell_centres(m_side, REF_SIZE), dtype=torch.float32, device=device)
    cy, cx = torch.meshgrid(centre, centre, indexing="ij")
    r_xy = torch.stack([cx.flatten(), cy.flatten()], dim=1)            # (m, 2) where every cell of the original looks
    dist = (target[:, :, None, :] - r_xy).abs() * (REF_SIZE / STRIDE)  # (B, n, m, 2) distance in cells, per axis
    limit = half.clamp(min=0.5)[:, None, None, :]
    right = (dist <= limit).all(-1)                                    # cells of the original under the query cell
    right.scatter_(2, dist.amax(-1).argmin(-1, keepdim=True), True)    # always at least the nearest one
    beside = (dist <= limit + 1.0).all(-1) & ~right                    # their neighbours: neither right nor wrong

    sim = torch.einsum("bnd,cmd->bncm", q_cells, r_cells)              # every query cell against every cell of every original
    own = torch.eye(B, dtype=torch.bool, device=device)[:, None, :, None]
    logits = sim / TEMPERATURE
    everything = torch.logsumexp(logits.masked_fill(own & beside[:, :, None, :], float("-inf")).flatten(2), dim=2)
    answers = torch.logsumexp(logits.masked_fill(~(own & right[:, :, None, :]), float("-inf")).flatten(2), dim=2)
    match_loss = (everything - answers).mean()

    with torch.no_grad():
        released = teacher(ref)
    keep_loss = (1 - (model.describe(gp.mean(dim=(2, 3))) * released).sum(1)).mean()

    with torch.no_grad():
        index = torch.arange(B, device=device)
        best, where = sim[index, :, index].max(dim=-1)                 # (B, n) each query cell's best match in its own original
        other = sim[index, :, index.roll(1)].max(dim=-1).values        # and in another artwork of the batch
        stats = {"match": match_loss.item(), "keep": keep_loss.item(), "true score": best.mean().item(),
                 "false score": other.mean().item(), "located": right.gather(2, where[..., None]).float().mean().item()}
    return match_loss + KEEP_WEIGHT * keep_loss, stats

def new_student():
    model = copy.deepcopy(sscd)
    for name, p in model.net.named_parameters():
        p.requires_grad_(name.split(".")[0] in TRAINABLE)
    model.amp = True
    return model.eval()        # eval mode keeps the batch-norm statistics of the released model

teacher = copy.deepcopy(sscd)  # the released model, in mixed precision, for the keep term
teacher.amp = True

folders = TrainBatches(train_paths, True, 1).folders
print(f"{len(train_paths):,} training artworks; {len(folders)} folders hold at least {TRAIN_BATCH} of them"
      + (f" (median {int(np.median([len(f) for f in folders])):,} artworks)" if folders else ""))
student = new_student()
if device == "cuda":
    torch.cuda.reset_peak_memory_stats()
torch.manual_seed(SEED)
batch = TrainBatches(train_paths, True, 1).__getitem__(0, size=max(QUERY_SCALES))    # the largest query size, for the memory check
loss, stats = dense_loss(student, batch)
loss.backward()
print(f"one training step ran (query size {batch[0].shape[-1]}). loss {loss.item():.3f}", {k: round(v, 3) for k, v in stats.items()})
if device == "cuda":
    print(f"peak GPU memory: {torch.cuda.max_memory_allocated() / 2**30:.1f} GB (lower TRAIN_BATCH if this is close to the limit)")
del student, batch, loss
if device == "cuda":
    torch.cuda.empty_cache()

# %% [markdown]
# ## 8. Baselines and the control
#
# The released SSCD and SIFT on the benchmark, before anything is trained.
#
# - The first five columns of the average precision and recall tables are Stage 4's and should match its numbers. If they do not, stop here.
#   Location will differ from Stage 4 for the local rows, because the cells are placed differently (last table).
# - **SSCD local, best half** is the control. Compare it with *SSCD local, multi-scale* in the lighting and combined columns.
# - The location table at the end compares the two ways of placing a cell.

# %%
if SMOKE_TEST:
    print("SMOKE TEST: random stand-in model on synthetic images. These numbers mean nothing.\n")
add_methods({"SSCD global": pairs["SSCD global"].to_numpy()}, {})
add_methods(*score_pairs({"SSCD ": sscd}, "scores_baseline", with_sift=True, block_centres=True))
BASELINES = ["SSCD global"] + ["SSCD " + kind for kind in KINDS] + SIFT_METHODS
size = results().iloc[0]
print(f"each crop size and condition: {int(size['true pairs'])} true pairs and {int(size['false pairs'])} false pairs\n")
print("average precision, averaged over crop sizes\n" + by_condition("AP", BASELINES).to_string() + "\n")
print("recall at 1% false positives, averaged over crop sizes\n" + by_condition("recall at 1% FP", BASELINES).to_string() + "\n")
print("location (IoU) for true pairs, averaged over crop sizes\n" + by_condition("IoU", BASELINES).to_string() + "\n")
print("one threshold for everything\n" + pooled(BASELINES).to_string() + "\n")
for condition in ["lighting", "combined"]:
    print(f"average precision by crop size, {condition} queries\n{by_size('AP', condition, BASELINES).to_string()}\n")

centre_table = pd.DataFrame({f"{frac:.0%}": {"cell at the middle of its block (Stage 4)": iou_mean("SSCD local (block centres)", "clean", frac),
                                             "cell at its receptive-field centre": iou_mean("SSCD local", "clean", frac)}
                             for frac in PAIR_FRACTIONS}).round(3)
print("where a cell looks: location (IoU) of SSCD local on clean queries, by crop size\n" + centre_table.to_string()
      + f"\n(this notebook uses the {'second' if RF_CENTRES else 'first'} row; set RF_CENTRES to switch)\n")

# %% [markdown]
# ## 9. Train
#
# Each run starts from the released weights. The second run is the same without lighting effects on the queries:
# it shows how much of any gain comes from the dense loss itself and how much from having seen lighting effects.
# Checkpoints are written during training, so a run that is interrupted in the same session continues where it stopped.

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
    loader = DataLoader(TrainBatches(train_paths, lighting_on, TRAIN_STEPS - step), batch_size=None, num_workers=NUM_WORKERS)
    t0, recent = time.time(), []
    for batch in loader:
        for group in opt.param_groups:
            group["lr"] = LR * lr_at(step)
        loss, stats = dense_loss(model, batch)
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

trained, changes = {}, {}
for run, options in RUNS.items():
    trained[run] = train(run, options["lighting"])
    trained[run].amp = False               # evaluate in full precision, like the baseline
    changes[run] = layer_change(trained[run])
    if device == "cuda":
        torch.cuda.empty_cache()

# %%
logs = {run: pd.read_csv(WORK_DIR / f"{slug(run)}_log.csv") for run in RUNS if (WORK_DIR / f"{slug(run)}_log.csv").exists()}
if logs:
    fig, ax = plt.subplots(1, 4, figsize=(19, 3.8))
    for run, log in logs.items():
        ax[0].plot(log.step, log.match, label=run)
        ax[1].plot(log.step, log["true score"], label=f"{run}: own original")
        ax[1].plot(log.step, log["false score"], "--", label=f"{run}: another artwork")
        ax[2].plot(log.step, log.located, label=run)
        ax[3].plot(log.step, log.keep, label=run)
    for a, title in zip(ax, ["matching loss", "score (mean best match over the query's cells)",
                             "share of query cells that find a right cell", "distance from released SSCD (whole images)"]):
        a.set_title(title, fontsize=10); a.set_xlabel("step"); a.grid(alpha=0.3); a.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(WORK_DIR / "training.png", dpi=150); plt.show()

print("relative change of the weights in each part of the network (0 = frozen)")
print(pd.DataFrame(changes).round(4).to_string())

# %% [markdown]
# ## 10. Results
#
# The trained models on the same pairs. The first table holds the comparisons this stage was built for; the full tables follow.

# %%
add_methods(*score_pairs({f"{run}: ": model for run, model in trained.items()}, "scores_trained"))
TRAINED = [f"{run}: {kind}" for run in RUNS for kind in KINDS]
ALL_METHODS = BASELINES + TRAINED
results().to_csv(WORK_DIR / "results.csv", index=False)
pairs.to_csv(WORK_DIR / "pairs.csv", index=False)

def headline(methods):
    r = results().set_index(["method", "condition", "frac"])
    rows = {}
    for m in methods:
        rows[m] = {"AP clean 5%": r.AP[(m, "clean", 0.05)], "AP lighting 5%": r.AP[(m, "lighting", 0.05)],
                   "AP combined 10%": r.AP[(m, "combined", 0.10)], "AP combined 5%": r.AP[(m, "combined", 0.05)],
                   "recall at 1% FP, one threshold (Stage 4's five)": r["recall at 1% FP"][(m, "pooled: Stage 4's five", 0.0)],
                   "IoU combined": iou_mean(m, "combined") if m in iou else np.nan}
    return pd.DataFrame(rows).T.round(3)

if SMOKE_TEST:
    print("SMOKE TEST: random stand-in model on synthetic images. These numbers mean nothing.\n")
KEY = (["SSCD regions", "SSCD local, multi-scale", "SSCD local, best half"] + SIFT_METHODS[-1:]
       + [f"{run}: {kind}" for run in RUNS for kind in ["regions", "local, multi-scale", "local, best half"]])
print("the comparisons this stage was built for\n" + headline(KEY).to_string() + "\n")
print("average precision, averaged over crop sizes\n" + by_condition("AP", ALL_METHODS).to_string() + "\n")
print("recall at 1% false positives, averaged over crop sizes\n" + by_condition("recall at 1% FP", ALL_METHODS).to_string() + "\n")
print("location (IoU) for true pairs, averaged over crop sizes\n" + by_condition("IoU", ALL_METHODS).to_string() + "\n")
print("one threshold for everything\n" + pooled(ALL_METHODS).to_string() + "\n")
for condition in ["clean", "lighting", "combined", "flipped", "strong perspective"]:
    print(f"average precision by crop size, {condition} queries\n{by_size('AP', condition, ALL_METHODS).to_string()}\n")
for condition in ["clean", "combined"]:
    print(f"location (IoU) by crop size, {condition} queries\n{by_size('IoU', condition, ALL_METHODS).to_string()}\n")

# %%
PLOTTED = (["SSCD regions", "SSCD local, multi-scale"] + SIFT_METHODS[-1:] + [f"{run}: local, multi-scale" for run in RUNS])
ticks = [f * 100 for f in PAIR_FRACTIONS]
per_cell = results()
for metric in ["AP", "IoU"]:
    fig, axes = plt.subplots(1, len(CONDITIONS), figsize=(3.4 * len(CONDITIONS), 3.8), sharey=True)
    for a, condition in zip(axes, CONDITIONS):
        for c, m in enumerate(PLOTTED):
            r = per_cell[(per_cell.method == m) & (per_cell.condition == condition)]
            a.plot(r.frac * 100, r[metric], "o-" if m.startswith(tuple(RUNS)) else "o--", color=f"C{c}", label=m, markersize=4)
        a.set_xscale("log"); a.set_xticks(ticks); a.set_xticklabels([f"{v:g}%" for v in ticks])
        a.invert_xaxis(); a.set_ylim(0, 1.02); a.set_title(condition); a.grid(alpha=0.3)
        a.set_xlabel("crop area (% of the artwork)")
    axes[0].set_ylabel("average precision" if metric == "AP" else "location (IoU), true pairs"); axes[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(WORK_DIR / f"{metric.lower()}_by_condition.png", dpi=150); plt.show()

# %% [markdown]
# ## 11. What the cells see
#
# True pairs at a small crop size under the combined condition. The coloured overlay is, for each cell of the query, how well its best match in the original fits
# (yellow = a confident match, dark = none). A glare spot or shadow shows up as a dark patch. On the right, red is where the query really came from and the other boxes are each model's answer.

# %%
@torch.no_grad()
def show_cells(frac=0.10, condition="combined", n=3):
    shown = {"released SSCD": sscd, **{run: trained[run] for run in list(RUNS)[:1]}}
    colors = [(0, 90, 255), (255, 150, 0)]
    picks = pairs[(pairs.label == 1) & (pairs.frac == frac) & (pairs.condition == condition)].head(n)
    if picks.empty:
        return
    fig, axes = plt.subplots(len(picks), 2 + len(shown), figsize=(3.4 * (2 + len(shown)), 3.5 * len(picks)), squeeze=False)
    for ax_row, (_, p) in zip(axes, picks.iterrows()):
        q = queries.iloc[p["query"]]
        src = Image.open(DATA_DIR / manifest.path[p.ref]).convert("RGB")
        query_img = make_query(src, q)[0]
        x, r = normalize(query_img)[None].to(device), normalize(to_unit(src, REF_SIZE))[None].to(device)
        marked, line = src.copy(), max(3, src.width // 150)
        draw = ImageDraw.Draw(marked)
        size = np.array([src.width, src.height, src.width, src.height])
        ax_row[0].imshow(query_img.permute(1, 2, 0).numpy()); ax_row[0].set_title(f"query ({frac:.0%}, {condition})", fontsize=9)
        for a, color, (name, model) in zip(ax_row[1:], colors, shown.items()):
            gq, gr = model.grid_p(x), model.grid_p(r)
            score, sim, cell = local_match(model.cells(gq), model.cells(gr))
            n_side, m_side = gq.shape[-1], gr.shape[-1]
            a.imshow(query_img.permute(1, 2, 0).numpy())
            a.imshow(sim.view(n_side, n_side).cpu().numpy(), cmap="viridis", vmin=0, vmax=1, alpha=0.7,
                     extent=(0, QUERY_SIZE, QUERY_SIZE, 0), interpolation="nearest")
            a.set_title(f"{name}: score {score.item():.2f}", fontsize=9)
            x0, y0, x1, y1 = fit_box(sim[0].cpu().numpy(), cell[0].cpu().numpy(), cell_centres(n_side, QUERY_SIZE),
                                     cell_centres(m_side, REF_SIZE)) * size
            if x1 > x0 and y1 > y0:
                draw.rectangle([x0, y0, x1, y1], outline=color, width=line)
        draw.rectangle((q[["tx0", "ty0", "tx1", "ty1"]].to_numpy(dtype=float) * size).tolist(), outline=(255, 0, 0), width=line)
        marked.thumbnail((500, 500))
        ax_row[-1].imshow(marked); ax_row[-1].set_title("red: truth, blue: released, orange: " + list(RUNS)[0], fontsize=9)
        for a in ax_row:
            a.axis("off")
    fig.tight_layout(); fig.savefig(WORK_DIR / "cells.png", dpi=120); plt.show()

show_cells()

# %% [markdown]
# ## How to read the results
#
# - **The control first.** If *SSCD local, best half* already matches the trained rows under lighting, the gain came from the score and not from training. Say so in the report.
# - **Trained against the numbers to beat** (the first table): combined 10% against 0.912, combined 5% against 0.719, recall with one threshold against 0.883, location against 0.772.
#   Those four are Stage 4's and are reproduced by the baseline rows of this notebook.
# - **Clean 5% must not fall.** Training for lighting should not cost accuracy where the untrained descriptors were already near the ceiling.
# - **Trained against trained (no lighting).** The difference in the lighting and combined columns is what seeing lighting effects during training bought;
#   whatever both runs gain over the released model comes from the dense loss.
# - **The regions rows of the trained models** show whether training the cells also changed the pooled descriptors, for better or worse.
# - **Flipped and strong perspective** were in the training augmentations. They tell you whether the cells learned those changes, not whether they generalise to unseen ones.
#
# **What this does not show.** The lighting effects in the test are drawn from the same generator as the ones in training, on different artworks.
# A real photograph of a painting under gallery light is the test that would settle it.
#
# Files written to `WORK_DIR`: the trained weights (`trained.pt`, ...), `results.csv`, `pairs.csv` (every pair with every method's score),
# `scores_baseline.npz` and `scores_trained.npz` (scores and boxes), the training logs and the plots.
