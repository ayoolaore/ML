# %% [markdown]
# # Stage 6: lighting the model has not seen
#
# Stage 5 trained SSCD's local descriptors and closed most of the gap under lighting effects. But its test drew its lighting from the same generator as its training
# (uneven brightness, a red or blue cast, one soft shadow, one round glare spot), on different artworks.
# That shows the model learned those four effects. It does not show that it copes with light in general.
#
# This notebook scores the same models on **lighting effects that were never used in training**, on the same artworks and crops, with pairs made the same way.
# Nothing is trained here.
#
# | condition | what it imitates | how it differs from the training effects |
# |---|---|---|
# | tone | wrong exposure and white balance | a tone curve, contrast and saturation changes, a green or magenta tint; training had a small gain and a slight red or blue cast |
# | spotlight | one picture light | brightness falls off around a point, down to a quarter to a half; training had a gentle straight ramp |
# | hard shadows | blinds, a railing, something standing in the light | sharp edges, in bars or a wedge; training had one soft-edged shadow |
# | reflection | a window reflected in the glass over the painting | a bright slanted patch crossed by glazing bars, plus haze; training had a round glare spot |
# | low light | a photograph taken in a dim room | sensor noise and coarse brightness steps; training had no noise |
# | unseen combined | all of it at once | perspective, two of the five effects, blur and JPEG: the counterpart of Stage 5's *combined* |
#
# Three of Stage 5's conditions are kept (clean, lighting, combined) and rendered identically, so its numbers can be checked here
# and seen and unseen lighting sit side by side.
#
# **To run on Kaggle:**
#
# 1. Attach the same image dataset as before.
# 2. Attach the trained models: Add Input, then your Stage 5 notebook (the output of its saved version), or a dataset holding `trained.pt` and `trained__no_lighting.pt`.
# 3. Turn on the GPU and Internet, then Save Version > Save & Run All.
#
# The second cell stops with a message if the models are not found.

# %%
import os, io, json, math, time, copy
from pathlib import Path

ON_KAGGLE = Path("/kaggle/working").exists()
SMOKE_TEST = os.environ.get("SMOKE_TEST") == "1"   # tiny local run with a stand-in model, to check the code

DATA_DIR = None            # same image folder as Stage 1; None = everything under /kaggle/input
SPLIT_DIR = None           # folder holding manifest.csv from an earlier stage; None = look for it, rebuild if not found
CHECKPOINT_DIR = None      # folder holding Stage 5's trained.pt and trained__no_lighting.pt; None = look for them
TRAIN_IF_MISSING = False   # True: if a model is not found, train it here exactly as Stage 5 did (hours) instead of stopping
WORK_DIR = Path("/kaggle/working/stage6") if ON_KAGGLE else Path("work/stage6")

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
SEEN_CONDITIONS = ["clean", "lighting", "combined"]                 # Stage 5's, rendered identically
STAGE5_INDEX = {"clean": 0, "lighting": 1, "combined": 4}           # their places in Stage 5's list of conditions, which their random seeds depend on
UNSEEN_EFFECTS = ["tone", "spotlight", "hard shadows", "reflection", "low light"]      # never used in training
UNSEEN_CONDITIONS = UNSEEN_EFFECTS + ["unseen combined"]
CONDITIONS = SEEN_CONDITIONS + UNSEEN_CONDITIONS                    # "clean" must stay first
WARPED = ["combined", "unseen combined"]                            # conditions that also move the corners of the crop, then blur it
N_HARD_NEGATIVES = 3       # look-alike candidates per query
PERSPECTIVE_JITTER = 0.12  # each corner of the crop moves by up to this share of the crop's side

# The methods
QUERY_SIZE = 320
REF_SIZE = 640             # candidate originals are described at this size
INDEX_SIZE = 320           # size used for the search that finds look-alikes, and for the SSCD global baseline
QUERY_SCALES = [320, 224, 160, 112]
REGION_SCALES = [1.0, 0.7, 0.5, 0.3]
REGIONS_PER_SIDE = [1, 2, 3, 4]
BEST_SHARE = 0.5           # "best half": score a pair on this share of the query's cells, the best-matching ones
RF_CENTRES = True          # a cell's position is the centre of its receptive field, as in Stage 5
SIFT_FEATURES = (500, 1500)            # most keypoints kept in a query and in a candidate
SIFT_RATIO, SIFT_REPROJ = 0.75, 6.0    # Lowe's ratio test; RANSAC tolerance in pixels

# The two models of Stage 5. The training settings below are Stage 5's and matter only if TRAIN_IF_MISSING is used.
RUNS = {"trained": dict(lighting=True), "trained (no lighting)": dict(lighting=False)}
TRAIN_STEPS = 2500
TRAIN_BATCH = 16
MIN_TRAIN_FRAC = 0.03
WHOLE_PROB = 0.1
WARP_PROB, TRAIN_JITTER = 0.5, 0.30
LIGHT_PROB, BLUR_PROB, FLIP_PROB = 0.7, 0.3, 0.25
SAME_FOLDER_PROB = 0.5
LR = 2e-5
WARMUP_STEPS = 200
TEMPERATURE = 0.07
KEEP_WEIGHT = 1.0
TRAINABLE = ["layer2", "layer3", "layer4", "fc"]
CHECKPOINT_EVERY = 250

EVAL_BATCH = 48
NUM_WORKERS = 4
STRIDE = 32                # pixels per cell of the feature grid
MODEL_NAME = "sscd_disc_mixup"
MODEL_URL = "https://dl.fbaipublicfiles.com/sscd-copy-detection/" + MODEL_NAME

if SMOKE_TEST:
    WORK_DIR = Path(os.environ.get("SMOKE_WORK", "work/smoke_stage6"))
    CHECKPOINT_DIR = os.environ.get("SMOKE_STAGE5", "work/smoke_stage5")
    TRAIN_IF_MISSING = os.environ.get("SMOKE_TRAIN") == "1"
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
              conditions=CONDITIONS, hard_negatives=N_HARD_NEGATIVES, jitter=PERSPECTIVE_JITTER,
              query_size=QUERY_SIZE, ref_size=REF_SIZE, index_size=INDEX_SIZE, query_scales=QUERY_SCALES,
              region_scales=REGION_SCALES, regions_per_side=REGIONS_PER_SIDE, best_share=BEST_SHARE, rf_centres=RF_CENTRES,
              sift=[HAVE_SIFT, *SIFT_FEATURES, SIFT_RATIO, SIFT_REPROJ], runs=list(RUNS),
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

# %%
# The trained models are looked for before anything slow starts.
def find_weights(run):
    name = slug(run) + ".pt"
    if CHECKPOINT_DIR is not None:
        places = [Path(CHECKPOINT_DIR)]
    else:
        places = [Path("/kaggle/working/stage5"), Path("work/stage5")]
        places += [p.parent for depth in range(1, 7) for p in sorted(Path("/kaggle/input").glob("*/" * depth + name))]
    return next((p / name for p in [WORK_DIR] + places if (p / name).exists()), None)

weight_paths = {run: find_weights(run) for run in RUNS}
for run, path in weight_paths.items():
    print(f"{run}: {path if path is not None else 'NOT FOUND'}")
missing = [run for run, path in weight_paths.items() if path is None]
assert not missing or TRAIN_IF_MISSING, (
    "Trained weights not found: " + ", ".join(slug(run) + ".pt" for run in missing) + ". "
    "Attach the output of your Stage 5 notebook to this one (Add Input), or upload the files as a dataset, or set CHECKPOINT_DIR. "
    "To train the models here instead, set TRAIN_IF_MISSING = True.")
if missing:
    print("These will be trained here, as in Stage 5:", ", ".join(missing))

# %% [markdown]
# ## 1. The split
#
# Taken from an earlier stage's output if it can be found, otherwise rebuilt from the same seed.
# The artworks Stage 5 trained on are the ones no test ever touches: not query sources, not in the collection, not outside sources.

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
        inp, stages = Path("/kaggle/input"), ("stage1", "stage2", "stage3", "stage4", "stage5")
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
assert not missing or len(train_paths) >= TRAIN_BATCH, "no training images left in the split"

# %% [markdown]
# ## 2. The queries
#
# One crop per size from every source artwork (Stage 1's crops), rendered under every condition.
#
# **Seen in training** (Stage 5's conditions, with Stage 5's random seeds, so the images are the same):
#
# - **lighting:** uneven brightness, a slight red or blue cast, a soft shadow and a round glare spot.
# - **combined:** perspective (corners moved by up to 12%), lighting, then blur and JPEG.
#
# **Not seen in training**, one effect at a time:
#
# - **tone:** a tone curve (mid-tones darker or brighter), flatter or harsher contrast, a green or magenta tint, washed-out or heavy colour.
# - **spotlight:** light concentrated around one point, dim elsewhere.
# - **hard shadows:** sharp-edged bars, or a sharp-edged wedge.
# - **reflection:** a bright, out-of-focus window shape with glazing bars, laid over the picture, and a thin haze.
# - **low light:** the picture underexposed, sensor noise added, stored in 8 bits and brightened again.
# - **unseen combined:** perspective, two of the five effects picked at random, then blur and JPEG.
#
# The strengths were set by eye and by how far the pixels move, to be in the range of the training effects. Section 4 measures how strong each one turned out to be for the released model.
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

# The effects below are used only for testing. Nothing in training calls them.
def _grid(img):
    _, H, W = img.shape
    return torch.linspace(0, 1, H)[:, None], torch.linspace(0, 1, W)[None, :]

def _uniform(generator):
    return lambda a, b: a + (b - a) * torch.rand((), generator=generator).item()

def tone(img, generator=None):
    """Exposure and colour: a tone curve, flatter or harsher contrast, a green or magenta tint, washed-out or heavy colour."""
    u = _uniform(generator)
    gamma = math.exp(u(math.log(1.3), math.log(1.9)) * (1 if u(0, 1) < 0.5 else -1))     # mid-tones darker or brighter
    img = img.clamp(0, 1) ** gamma
    contrast = u(0.6, 0.8) if u(0, 1) < 0.5 else u(1.2, 1.5)
    img = (img - 0.5) * contrast + 0.5
    t = u(0.12, 0.25) * (1 if u(0, 1) < 0.5 else -1)                                     # green (+) or magenta (-)
    img = img * torch.tensor([1 - t / 2, 1 + t, 1 - t / 2])[:, None, None]
    grey = img.mean(dim=0, keepdim=True)
    saturation = u(0.4, 0.7) if u(0, 1) < 0.5 else u(1.3, 1.6)
    return (grey + (img - grey) * saturation).clamp(0, 1)

def spotlight(img, generator=None):
    """One picture light: bright where it points, dim away from it."""
    u = _uniform(generator)
    ys, xs = _grid(img)
    cx, cy, rx, ry = u(0.0, 1.0), u(0.0, 1.0), u(0.35, 0.7), u(0.35, 0.7)
    d2 = ((xs - cx) / rx) ** 2 + ((ys - cy) / ry) ** 2
    floor, peak = u(0.25, 0.45), u(1.0, 1.35)
    return (img * (floor + (peak - floor) / (1 + d2) ** 1.5)).clamp(0, 1)

def hard_shadows(img, generator=None):
    """Sharp-edged shadows: the bars of a blind or railing, or the corner of something standing in the light."""
    u = _uniform(generator)
    ys, xs = _grid(img)
    angle = u(0, math.pi)
    along = xs * math.cos(angle) + ys * math.sin(angle)
    if u(0, 1) < 0.5:                                                                    # bars
        period, share, phase = u(0.12, 0.35), u(0.3, 0.6), u(0, 1)
        shade = (((along / period + phase) % 1.0) < share).float()
    else:                                                                                # a wedge: two straight edges meeting at a point
        px, py, opening = u(0.2, 0.8), u(0.2, 0.8), u(0.5, 1.4)
        a1, a2 = angle, angle + opening
        s1 = (xs - px) * math.cos(a1) + (ys - py) * math.sin(a1)
        s2 = (xs - px) * math.cos(a2) + (ys - py) * math.sin(a2)
        shade = ((s1 > 0) & (s2 < 0)).float()
        if shade.mean() < 0.15 or shade.mean() > 0.85:                                   # nearly nothing or nearly everything in shadow: use one edge
            shade = (s1 > 0).float()
    shade = TF.gaussian_blur(shade[None], [5, 5], [1.0, 1.0])[0]                         # an edge a pixel or two wide
    return (img * (1 - u(0.45, 0.75) * shade)).clamp(0, 1)

def reflection(img, generator=None):
    """A window reflected in the glass over the painting: a bright slanted patch crossed by glazing bars, and a thin haze over everything."""
    u = _uniform(generator)
    ys, xs = _grid(img)
    cx, cy, angle, shear = u(0.15, 0.85), u(0.15, 0.85), u(-0.5, 0.5), u(-0.4, 0.4)
    w, h = u(0.3, 0.7), u(0.35, 0.8)
    dx, dy = xs - cx, ys - cy
    a = (dx * math.cos(angle) + dy * math.sin(angle)) / w + shear * dy                   # position across the window, -0.5 .. 0.5 inside it
    b = (-dx * math.sin(angle) + dy * math.cos(angle)) / h
    panes_x, panes_y, bar = int(u(1, 3.99)), int(u(1, 3.99)), u(0.04, 0.09)
    inside = ((a.abs() < 0.5) & (b.abs() < 0.5)).float()
    glass = ((((a + 0.5) * panes_x) % 1.0 > bar) & (((b + 0.5) * panes_y) % 1.0 > bar)).float()
    sigma = u(1.5, 4.0)                                                                  # reflections are out of focus
    patch = TF.gaussian_blur((inside * glass)[None], [15, 15], [sigma, sigma])[0]
    light = u(0.4, 0.75) * patch * torch.tensor([0.92, 0.96, 1.0])[:, None, None]        # daylight
    haze = u(0.05, 0.15)
    img = img.clamp(0, 1) * (1 - haze) + haze * 0.85
    return (1 - (1 - img) * (1 - light)).clamp(0, 1)

def low_light(img, generator=None):
    """A photograph taken in a dim room: too little light, sensor noise, and the camera brightening the result."""
    u = _uniform(generator)
    gain = u(0.1, 0.3)                                                                  # share of the light that reaches the sensor
    dark = img.clamp(0, 1) * gain
    noise = torch.randn(img.shape, generator=generator)
    dark = dark + noise * (dark * u(0.0005, 0.002) + u(0.003, 0.007) ** 2).sqrt()          # shot noise and read noise
    dark = (dark.clamp(0, 1) * 255).round() / 255                                        # 8-bit capture
    t = u(0.0, 0.1)
    return (dark / gain * torch.tensor([1 + t, 1.0, 1 - t])[:, None, None]).clamp(0, 1)

UNSEEN = {"tone": tone, "spotlight": spotlight, "hard shadows": hard_shadows, "reflection": reflection, "low light": low_light}
assert list(UNSEEN) == UNSEEN_EFFECTS

def make_query(im, q):
    """Render one query from its source artwork. Returns (image tensor in [0, 1], true box as fractions of the artwork)."""
    g = torch.Generator().manual_seed(int(q.seed))
    box = (q.x0, q.y0, q.x1, q.y1)
    if q.condition in WARPED:
        img, true_box = warp(im, box, g, PERSPECTIVE_JITTER)
    else:
        img = TF.to_tensor(TF.resize(im.crop(box), [QUERY_SIZE, QUERY_SIZE]))
        true_box = (q.x0 / im.width, q.y0 / im.height, q.x1 / im.width, q.y1 / im.height)
    if q.condition in ("lighting", "combined"):
        img = lighting(img, g)
    if q.condition in UNSEEN:
        img = UNSEEN[q.condition](img, g)
    if q.condition == "unseen combined":                                  # two different effects, in the order light meets them: the scene first, the camera last
        picks = [UNSEEN_EFFECTS[i] for i in torch.randperm(len(UNSEEN_EFFECTS), generator=g)[:2].tolist()]
        for name in sorted(picks, key=["spotlight", "hard shadows", "reflection", "tone", "low light"].index):
            img = UNSEEN[name](img, g)
    if q.condition in WARPED:
        img = blur_jpeg(img, g)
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
        for condition in CONDITIONS:
            if condition in STAGE5_INDEX:        # Stage 5's seed, so the query is Stage 5's query
                seed = SEED * 1_000_003 + int(src) * 100 + k * 10 + STAGE5_INDEX[condition]
            else:                                # a range Stage 5 never used
                seed = 10**12 + int(src) * 1000 + k * 10 + UNSEEN_CONDITIONS.index(condition)
            rows.append(dict(group=group, source=int(src), in_collection=group < len(inside), frac=frac,
                             condition=condition, x0=x0, y0=y0, x1=x1, y1=y1, seed=seed))
queries = pd.DataFrame(rows)
n_per = len(PAIR_FRACTIONS) * len(CONDITIONS)        # queries per source artwork
print(f"{len(queries):,} queries from {len(group_sources)} artworks ({len(inside)} in the collection, {len(outside)} outside)")

shown = [g for g in range(len(group_sources))][:2]
fig, axes = plt.subplots(len(shown), len(CONDITIONS), figsize=(2.3 * len(CONDITIONS), 2.6 * len(shown)), squeeze=False)
for ax_row, g in zip(axes, shown):
    example = queries[(queries.group == g) & (queries.frac == 0.25)]
    with Image.open(DATA_DIR / manifest.path[example.source.iloc[0]]) as im:
        im = im.convert("RGB")
        for a, (_, q) in zip(ax_row, example.iterrows()):
            a.imshow(make_query(im, q)[0].permute(1, 2, 0).numpy()); a.axis("off")
            a.set_title(q.condition + ("" if q.condition in SEEN_CONDITIONS else " (unseen)"), fontsize=9)
fig.suptitle("a 25% crop of two artworks under each condition", fontsize=10)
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
# As in Stages 4 and 5: the released SSCD searches the collection (10,000 artworks, 30 regional descriptors each), and each query's false pairs are the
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
            # how far the pixels are from the clean query of the same crop (not defined when the crop is also warped)
            change = [float("nan") if c in WARPED else (img - made[i - i % len(CONDITIONS)][0]).abs().mean().item()
                      for i, ((img, _), c) in enumerate(zip(made, qs.condition))]
            return torch.stack([normalize(img) for img, _ in made]), torch.tensor([box for _, box in made]), torch.tensor(change), True
        except Exception:
            return torch.zeros(n_per, 3, QUERY_SIZE, QUERY_SIZE), torch.zeros(n_per, 4), torch.full((n_per,), float("nan")), False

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
        return d["desc"], d["box"], d["change"], d["ok"]
    descs, boxes, changes, oks = [], [], [], []
    for x, box, change, ok in DataLoader(QueryGroups(), batch_size=2, num_workers=NUM_WORKERS):
        descs.append(sscd(x.flatten(0, 1).to(device)).cpu()); boxes.append(box.flatten(0, 1)); changes.append(change.flatten())
        oks.append(ok.repeat_interleave(n_per))
    desc, box, change, ok = torch.cat(descs).numpy(), torch.cat(boxes).numpy(), torch.cat(changes).numpy(), torch.cat(oks).numpy()
    np.savez(cache, desc=desc, box=box, change=change, ok=ok)
    return desc, box, change, ok

ref_idx = manifest.index[manifest.split.isin(["query_source", "distractor"])].to_numpy()
ref_pos = {int(src): pos for pos, src in enumerate(ref_idx)}
ref_reg, ref_ok = index_images("collection", manifest.path[ref_idx].tolist())
out_reg, out_ok = index_images("outside", manifest.path[outside].tolist())
q_desc, q_true_box, q_change, q_ok = describe_queries()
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
# **How strong is each condition?** Two measures, averaged over all queries:
#
# - *pixel change*: the mean absolute difference from the clean query of the same crop, on a 0 to 1 scale;
# - *similarity to clean*: the cosine similarity between the released SSCD's descriptor of the query and of its clean version (1 = the model did not notice).
#
# If the unseen effects moved the released model much less than the seen lighting does, the test would be too easy to mean anything.

# %%
clean_of = np.arange(len(queries)) - np.arange(len(queries)) % len(CONDITIONS)      # the clean query of the same artwork and crop
queries["pixel change"] = q_change
queries["similarity to clean"] = (q_desc * q_desc[clean_of]).sum(1)
strength = queries[q_ok].groupby("condition")[["pixel change", "similarity to clean"]].mean().reindex(CONDITIONS[1:])
strength.insert(0, "in training", ["yes" if c in SEEN_CONDITIONS else "no" for c in strength.index])
strength.to_csv(WORK_DIR / "strength.csv")
print("how strong each condition is (pixel change is not given where the crop is also warped)\n" + strength.round(3).to_string())

# %% [markdown]
# ## 5. Comparing two sets of local descriptors
#
# Unchanged from Stage 5.
#
# - **Score.** For every local descriptor of the query, take its best cosine similarity among the candidate's local descriptors, then average over the query.
#   *Multi-scale* repeats this with the query at four sizes and keeps the best; *best half* averages over only the best-matching half of the query's cells.
# - **Location.** Each query cell points at its best-matching cell in the candidate; a scale and a shift per axis are fitted to those pointers, which gives a box.
# - **SIFT** with a ratio test and RANSAC, scored by the number of consistent matches. The mirror check of Stage 5 is left out, because no query here is mirrored.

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
    with np.errstate(invalid="ignore", over="ignore"):      # a degenerate fit has no finite values: the pair keeps its score and gets no box, as in Stage 5
        corners = np.float32([[0, 0], [QUERY_SIZE, 0], [QUERY_SIZE, QUERY_SIZE], [0, QUERY_SIZE]]) @ A[:, :2].T + A[:, 2]
    box = np.clip([corners[:, 0].min(), corners[:, 1].min(), corners[:, 0].max(), corners[:, 1].max()], 0, REF_SIZE) / REF_SIZE
    return float(inliers.sum()), box.tolist()

# %% [markdown]
# ## 6. Scoring and reporting
#
# One pass over the source artworks scores every pair with every model: the released SSCD and the two trained models. For each artwork its queries are rendered again (identically),
# its candidates are loaded at 640 pixels, and each model produces four scores per pair: regions, local, local multi-scale and local best half.
#
# - **Average precision:** how well a score separates true pairs from look-alikes, for one crop size and condition.
# - **Recall at 1% false positives:** the share of true pairs accepted when the threshold lets through 1% of the false pairs.
# - **Location (IoU):** overlap between the predicted box and where the query really came from, for true pairs.
# - **One threshold:** the same two numbers with several conditions and all crop sizes pooled: clean with the seen conditions, and clean with the unseen ones.

# %%
group_pairs = {g: p for g, p in pairs.groupby("group")}
group_list = sorted(group_pairs)
KINDS = ["regions", "local", "local, multi-scale", "local, best half"]
SIFT_METHODS = ["SIFT"] if HAVE_SIFT else []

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
        sift, error = np.full((len(p), 5), np.nan, np.float32), ""    # score and box
        if self.with_sift:
            try:
                fq = [sift_features(x, SIFT_FEATURES[0]) for x in q_img]
                fr = [sift_features(x, SIFT_FEATURES[1]) for x in r_img]
                for row, (a, b) in enumerate(zip(q_local, r_local)):
                    score, box = sift_match(fq[a], fr[b])
                    sift[row] = [score, *box]
            except Exception as e:
                error = repr(e)
        return (torch.stack([normalize(x) for x in q_img]), torch.stack([normalize(x) for x in r_img]),
                torch.from_numpy(q_local), torch.from_numpy(r_local), torch.from_numpy(sift), error)

@torch.no_grad()
def score_pairs(models, cache_name, with_sift=False):
    """models: {prefix: model}. Returns {method: score per pair} and {method: box per pair}; methods are named prefix + kind."""
    cache = WORK_DIR / f"{cache_name}.npz"
    if cache.exists():
        d = np.load(cache)
        return ({k[6:]: d[k] for k in d.files if k.startswith("score ")}, {k[4:]: d[k] for k in d.files if k.startswith("box ")})
    with_sift = with_sift and HAVE_SIFT
    names = [prefix + kind for prefix in models for kind in KINDS] + (SIFT_METHODS if with_sift else [])
    scores = {m: np.full(len(pairs), np.nan, np.float32) for m in names}
    boxes = {m: np.full((len(pairs), 4), np.nan, np.float32) for m in names}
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
            def box_at(scale, j):
                _, _, sim, cell, n_side = per_scale[scale]
                return fit_box(sim[j], cell[j], cell_centres(n_side, QUERY_SCALES[scale]), cell_centres(m_side, REF_SIZE))
            for j in true:
                boxes[prefix + "local"][rows[j]] = box_at(single, j)
                boxes[prefix + "local, multi-scale"][rows[j]] = box_at(means[:, j].argmax(), j)
                boxes[prefix + "local, best half"][rows[j]] = box_at(halves[:, j].argmax(), j)

        if with_sift:
            scores["SIFT"][rows], boxes["SIFT"][rows] = sift[:, 0].numpy(), sift[:, 1:5].numpy()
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
POOLS = {"clean + seen": SEEN_CONDITIONS, "clean + unseen": ["clean"] + UNSEEN_CONDITIONS}       # condition sets that share one threshold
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

def by_condition(metric, methods, conditions=None, frac=None):
    """Rows: methods. Columns: conditions, at one crop size or averaged over crop sizes."""
    r = results()
    r = r[~r.condition.str.startswith("pooled")]
    if frac is not None:
        r = r[r.frac == frac]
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
# ## 7. The trained models
#
# Stage 5's two models, loaded from its output: `trained` saw lighting effects during training, `trained (no lighting)` did not.
#
# The table printed underneath is a fingerprint of the weights. For the models whose results Stage 5 reported, the `fc` row reads 0.0174 and 0.0164.
#
# The first cell is Stage 5's training code, unchanged. It runs only if a model was not found and `TRAIN_IF_MISSING` is set.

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

# %%
if missing:                                # one step first, so a memory problem shows before the long run
    student = new_student()
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(SEED)
    batch = TrainBatches(train_paths, True, 1).__getitem__(0, size=max(QUERY_SCALES))
    loss, stats = dense_loss(student, batch)
    loss.backward()
    print(f"one training step ran (query size {batch[0].shape[-1]}). loss {loss.item():.3f}", {k: round(v, 3) for k, v in stats.items()})
    if device == "cuda":
        print(f"peak GPU memory: {torch.cuda.max_memory_allocated() / 2**30:.1f} GB (lower TRAIN_BATCH if this is close to the limit)")
    del student, batch, loss

trained, changes = {}, {}
for run, options in RUNS.items():
    if weight_paths[run] is None:
        trained[run] = train(run, options["lighting"])
    else:
        trained[run] = new_student()
        trained[run].load_state_dict(torch.load(weight_paths[run], map_location=device))
        print(f"{run}: loaded {weight_paths[run]}")
    trained[run].amp = False               # evaluate in full precision, like the released model
    for p in trained[run].parameters():
        p.requires_grad_(False)
    changes[run] = layer_change(trained[run])
    if device == "cuda":
        torch.cuda.empty_cache()
print("\nrelative change of the weights in each part of the network, against the released SSCD (0 = unchanged)")
print(pd.DataFrame(changes).round(4).to_string())

# %% [markdown]
# ## 8. Results
#
# The check against Stage 5 comes first: the clean, lighting and combined columns must reproduce its numbers, or the rest cannot be compared with it.
# Then the tables this stage was built for, then the full tables.

# %%
if SMOKE_TEST:
    print("SMOKE TEST: random stand-in model on synthetic images. These numbers mean nothing.\n")
add_methods({"SSCD global": pairs["SSCD global"].to_numpy()}, {})
add_methods(*score_pairs({"SSCD ": sscd, **{f"{run}: ": model for run, model in trained.items()}}, "scores", with_sift=True))
RELEASED = ["SSCD global"] + ["SSCD " + kind for kind in KINDS] + SIFT_METHODS
TRAINED = [f"{run}: {kind}" for run in RUNS for kind in KINDS]
ALL_METHODS = RELEASED + TRAINED
KEY = ["SSCD regions", "SSCD local, multi-scale"] + SIFT_METHODS + [f"{run}: local, multi-scale" for run in RUNS]
results().to_csv(WORK_DIR / "results.csv", index=False)
pairs.to_csv(WORK_DIR / "pairs.csv", index=False)
size = results().iloc[0]
print(f"each crop size and condition: {int(size['true pairs'])} true pairs and {int(size['false pairs'])} false pairs\n")

# Stage 5's run: average precision averaged over crop sizes, for clean, lighting and combined queries
STAGE5_AP = {"SSCD regions": (0.987, 0.932, 0.913), "SSCD local, multi-scale": (0.991, 0.917, 0.873), "SIFT": (0.953, 0.925, 0.847),
             "trained: local, multi-scale": (0.998, 0.989, 0.980), "trained (no lighting): local, multi-scale": (0.998, 0.878, 0.838)}
if not SMOKE_TEST:
    now = by_condition("AP", list(STAGE5_AP), SEEN_CONDITIONS)
    then = pd.DataFrame(STAGE5_AP, index=SEEN_CONDITIONS).T.reindex(now.index)
    worst = float((now - then).abs().to_numpy().max())
    print("check against Stage 5: average precision, averaged over crop sizes, on the conditions both stages have\n"
          + now.to_string() + "\n\nStage 5 reported\n" + then.to_string())
    print(f"largest difference {worst:.3f}: " + ("this run reproduces Stage 5.\n" if worst <= 0.0015 else
          "THIS RUN DOES NOT REPRODUCE STAGE 5. If only the trained rows differ, these are not the models Stage 5 reported (retrained?); "
          "if the released rows differ too, the benchmark itself has changed.\n"))

# %%
def gain(run, metric="AP"):
    """Trained minus released, both scored with local multi-scale: rows are crop sizes, columns are conditions."""
    r = results()
    r = r[~r.condition.str.startswith("pooled")]
    table = lambda m: r[r.method == m].pivot(index="frac", columns="condition", values=metric)[CONDITIONS]
    t = (table(f"{run}: local, multi-scale") - table("SSCD local, multi-scale")).sort_index(ascending=False)
    t.index = [f"{f:.0%}" for f in t.index]
    return t.round(3)

if SMOKE_TEST:
    print("SMOKE TEST: random stand-in model on synthetic images. These numbers mean nothing.\n")
print("columns: " + ", ".join(f"{c} ({'seen in training' if c in SEEN_CONDITIONS[1:] else 'unseen'})" for c in CONDITIONS[1:]) + "\n")
for frac in [0.05, 0.10]:
    print(f"average precision at {frac:.0%} crops\n" + by_condition("AP", KEY, frac=frac).to_string() + "\n")
for run in RUNS:
    print(f"what training changed: average precision of '{run}' minus the released model (both local, multi-scale), by crop size\n"
          + gain(run).to_string() + "\n")
print("one threshold for a set of conditions and all crop sizes\n" + pooled(ALL_METHODS).to_string() + "\n")
print("average precision, averaged over crop sizes\n" + by_condition("AP", ALL_METHODS).to_string() + "\n")
print("recall at 1% false positives, averaged over crop sizes\n" + by_condition("recall at 1% FP", ALL_METHODS).to_string() + "\n")
print("location (IoU) for true pairs, averaged over crop sizes\n" + by_condition("IoU", ALL_METHODS).to_string() + "\n")
for condition in UNSEEN_CONDITIONS:
    print(f"average precision by crop size, {condition} queries\n{by_size('AP', condition, ALL_METHODS).to_string()}\n")

# %%
ticks = [f * 100 for f in PAIR_FRACTIONS]
per_cell = results()
n_cols = 3
n_rows = math.ceil(len(CONDITIONS) / n_cols)
for metric in ["AP", "IoU"]:
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.2 * n_cols, 3.6 * n_rows), sharey=True, squeeze=False)
    for a, condition in zip(axes.flat, CONDITIONS):
        for c, m in enumerate(KEY):
            r = per_cell[(per_cell.method == m) & (per_cell.condition == condition)]
            a.plot(r.frac * 100, r[metric], "o-" if m.startswith(tuple(RUNS)) else "o--", color=f"C{c}", label=m, markersize=4)
        a.set_xscale("log"); a.set_xticks(ticks); a.set_xticklabels([f"{v:g}%" for v in ticks])
        a.invert_xaxis(); a.set_ylim(0, 1.02); a.grid(alpha=0.3)
        a.set_title(condition + ("" if condition == "clean" else " (seen in training)" if condition in SEEN_CONDITIONS else " (unseen)"), fontsize=10)
    for a in axes.flat[len(CONDITIONS):]:
        a.axis("off")
    for a in axes[-1]:
        a.set_xlabel("crop area (% of the artwork)")
    for a in axes[:, 0]:
        a.set_ylabel("average precision" if metric == "AP" else "location (IoU), true pairs")
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(WORK_DIR / f"{metric.lower()}_by_condition.png", dpi=150); plt.show()

# %% [markdown]
# ## 9. What the cells see
#
# True pairs at 10% crops under two of the unseen effects that damage part of the picture. The coloured overlay is, for each cell of the query, how well its best match in the original fits
# (yellow = a confident match, dark = none). On the right, red is where the query really came from and the other boxes are each model's answer.

# %%
@torch.no_grad()
def show_cells(condition, frac=0.10, n=2):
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
    fig.tight_layout(); fig.savefig(WORK_DIR / f"cells_{slug(condition)}.png", dpi=120); plt.show()

for condition in ["hard shadows", "reflection"]:
    show_cells(condition)

# %% [markdown]
# ## How to read the results
#
# - **The check against Stage 5 first.** If this run does not reproduce Stage 5 on clean, lighting and combined queries, stop: either the models or the benchmark are not the same.
# - **Then the strength table (section 4).** An unseen effect that leaves the released model's descriptor almost unchanged is too weak to test anything; one far stronger than the seen lighting is a harder test than Stage 5's.
# - **Then one column at a time, in the "what training changed" tables.** For each unseen effect there are three possible outcomes:
#   - the trained model gains about as much as it does under seen lighting: what it learned carries over to that effect;
#   - it gains little or nothing: it learned the training generator, and that effect is still an open problem;
#   - it loses against the released model: training cost robustness the released SSCD had. Stage 5 showed this can happen: the run without lighting was worse than the released model under lighting.
# - **The run without lighting is the control again.** Where both trained models gain under an unseen effect, the dense loss did it, not the lighting effects seen in training.
# - **SIFT is the bar under lighting.** It was the most lighting-robust untrained method in Stage 4; a trained model that beats the released one but not SIFT under an unseen effect has not solved it.
# - **Tone and low light change every pixel; spotlight, hard shadows and reflection change part of the picture.** If the trained model holds up on one kind and not the other, say which.
#
# **What this still does not show.** These are five more synthetic effects, written by the same hand as the training ones and tuned by eye. They are a harder test than Stage 5's, not a substitute for photographs of real paintings under real light.
#
# Files written to `WORK_DIR`: `results.csv`, `pairs.csv` (every pair with every method's score), `scores.npz` (scores and boxes), `strength.csv` and the plots.
