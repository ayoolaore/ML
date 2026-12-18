# Fingerprinting artworks to detect copies

CSCI E-82 final project, 2026.

**The problem.** [Musee](#the-musee-use-case) is an online art marketplace owned by the author. Verified artists upload their original works, and each work is fingerprinted. Later, someone may find an image that looks like a copy: a crop, an edit, or a version with different lighting. This project asks: **given a suspected copy and the original the artist uploaded, is one taken from the other, and from which part?**

**The approach.** Start from SSCD, a published copy-detection network (a ResNet-50). Compare images on a grid of local descriptors instead of one descriptor each, train those descriptors to survive small crops and uneven lighting, then combine them with SIFT, a classical method that fails in different places.

**The result.** A pair is accepted if either the trained model or SIFT is confident. At 1% false positives, that rule finds 96% of copies under the conditions used in training and 90% under lighting effects never used in training.

| Recall at 1% false positives | Clean + seen conditions | Clean + unseen lighting |
|---|---|---|
| SIFT | 0.867 | 0.851 |
| Released SSCD, local descriptors | 0.733 | 0.748 |
| Trained model | 0.956 | 0.798 |
| **Trained model or SIFT** | **0.957** | **0.900** |

Measured in Stage 7 on artworks not used to set the thresholds. "Seen" means clean, lighting, and combined (perspective, lighting, blur and JPEG).

## Stages

| Stage | Question | Finding |
|---|---|---|
| [1. Crop benchmark](01_crop_benchmark_baseline.ipynb) | How does SSCD cope as the crop gets smaller? | The right artwork comes first for about 99% of 25% crops, but only about 49% of 5% crops. |
| [2. Regional descriptors](02_regional_pooling.ipynb) | Why does it fail, and how much can be fixed without training? | Two causes add up: the crop is a small share of the descriptor, and it is magnified. Thirty region descriptors on a 640-pixel image raise 5% crops from 0.492 to 0.959. |
| [3. Crop-aware training](03_train_crop_aware.ipynb) | Can training make a cheaper search index work? | Partly. With thirty regions on a 320-pixel image, training raises 5% crops from 0.744 to 0.908, still short of the 0.959 that untrained SSCD reaches at 640 pixels. Adding lighting to the training raises 5% crops under lighting from 0.340 to 0.660. |
| [4. Verification benchmark](04_pair_benchmark_baselines.ipynb) | Given two images, is one a copy of the other? | Without lighting effects, untrained local descriptors are already near the ceiling. The gap is lighting on 10% and 5% crops. |
| [5. Training local descriptors](05_train_local_descriptors.ipynb) | Does training close that gap? | Yes. On 5% crops with combined distortions, average precision rises from 0.719 (the best untrained method, SIFT) to 0.923. |
| [6. Unseen lighting](06_unseen_lighting.ipynb) | Does the gain hold for lighting it was not trained on? | Partly. It carries over to a spotlight, but not to hard shadows or reflections. SIFT is much better under hard shadows. |
| [7. Combining with SIFT](07_combine_with_sift.ipynb) | Can one rule keep both strengths? | Yes, by accepting a pair when either method is confident. A fitted weighted score does worse under hard shadows. |

The project moved from *search* (Stages 1 to 3: which artwork is this from?) to *verification* (Stages 4 to 7: is this pair a copy?) because Stage 2 nearly solved the search on clean crops without any training.

## Files

```
short_report.pdf     the two-page report
presentation.pptx    the slides; presentation.pdf is the same deck as a PDF
01_ ... 07_*.ipynb   one notebook per stage
pdf/                 each stage's notebook as a PDF, with its outputs
runs/                the notebooks as they ran on Kaggle, with outputs
results/run_logs/    printed output of the Kaggle runs of Stages 1 to 4
results/stage6/      pairs.csv: every method's score for all 94,095 test pairs
results/stage7/      tables and figure from Stage 7
results/figures/     report figures, made by src/report_figures.py; cover.png is made by src/cover_image.py
src/                 the same code as plain Python, and build.py, which makes the notebooks
```

Outputs for Stages 1 to 6 are in `runs/`. Stage 7 already contains its outputs.

## Running it

**Stage 7** needs no GPU and no images. From this folder, open `07_combine_with_sift.ipynb` and run all cells, or:

```bash
python src/stage7.py
```

It takes well under a minute and reads `results/stage6/pairs.csv`.

**Stages 1 to 6** run on Kaggle with a T4 GPU and Internet turned on:

1. Attach the full-resolution WikiArt dataset [`steubk/wikiart`](https://www.kaggle.com/datasets/steubk/wikiart), about 80,000 images and 31 GB. Low-resolution copies do not work, because a 5% crop needs an original at least 800 pixels on its short side.
2. Run the notebook with Save Version > Save & Run All. SSCD's weights download by themselves.
3. For Stage 6, also attach [`ayoolanjoku/sscd-lighting-extended`](https://www.kaggle.com/datasets/ayoolanjoku/sscd-lighting-extended), which holds the two models that Stage 5 saves: `stage5/trained.pt` (the trained model in the results above) and `stage5/trained__no_lighting.pt` (the comparison model).

Each stage can run on its own. The split and the crops are rebuilt from a fixed seed if an earlier stage's output is not attached. Scoring took about 65 minutes for Stage 5's untrained baselines and 95 minutes for Stage 6.

**Quick check without data.** This runs a stage on a few generated images with a random model. It only shows that the code runs; the numbers mean nothing. Run Stage 1 first, because it makes the images.

```bash
SMOKE_TEST=1 MPLBACKEND=Agg python src/stage1.py
```

**Packages:** PyTorch, torchvision, NumPy, pandas, scikit-learn, matplotlib and Pillow. OpenCV is needed for SIFT in Stages 4 to 6; without it, those rows are skipped. To rebuild a notebook from its source (needs nbformat): `python src/build.py src/stage7.py 07_combine_with_sift.ipynb`. This clears its outputs.

## How the test works

- **Pairs.** Queries are crops covering 100%, 50%, 25%, 10% and 5% of an artwork. A true pair is a query and its original. False pairs are the query and the three most similar *other* artworks in a 10,000-image collection, so they are hard on purpose.
- **Half the queries have no original in the collection**, so every candidate shown for them is wrong.
- **No artwork is in both training and test.** 70,444 artworks are for training; the other 11,000 form the test collection and its queries.
- **Measures.** Average precision; recall at 1% false positives; and, for location, the overlap between the predicted and true box.

## The Musee use case

This is a design. The comparison in step 3 is what Stages 4 to 7 test. The service around it has not been built.

1. **Fingerprint.** When a verified artist uploads a work, it is resized to 640 x 640 and its fingerprint is stored with the artist's record.
2. **Request.** Someone submits a suspected copy and names the original it may come from.
3. **Compare.** The suspected copy is described in the same way and compared with the stored fingerprint. It counts as a match if either the trained model or SIFT is confident.
4. **Review.** A person sees the result with the matching region marked on the original, and decides.

**What the fingerprint contains**

| Part | Used for | Size per artwork |
|---|---|---|
| 400 local descriptors from the trained model (a 20 x 20 grid, 512 numbers each) | Deciding on a match | About 410 KB |
| Up to 1,500 SIFT keypoints | Deciding on a match, and placing it on the original | Up to about 200 KB |
| 30 region descriptors from the released SSCD | Finding the original when the request does not name one | About 31 KB |

Sizes are calculated from the settings, using 16-bit numbers for the descriptors and 8-bit numbers for SIFT. The original image should be kept too, for the reviewer and so that fingerprints can be rebuilt if the model changes.

**If the original is not named,** the region descriptors first pick out the closest few fingerprints, and step 3 runs on each. More comparisons mean more false alarms: at 1% per comparison, checking three originals could wrongly flag up to about 3% of requests.

**What a match means.** The submitted image was taken from the uploaded one. It does not show who made the work. That rests on Musee verifying the artist.

## Limitations

- **All distortions are synthetic.** No real photographs or copies found online were tested.
- **Near-identical works were left out** of the false pairs, so prints and editions of one work are untested.
- **The suspected copy was always part or all of the original.** A copy that sits inside a larger picture, such as a framed print on a wall, a product photo or a collage, was not tested.
- **New photographs of a physical work were not tested.** The copies here all come from the uploaded image file.
- **Two cases remain weak:** 5% crops under hard shadows (average precision 0.703) and under several unseen effects at once (0.691).
- **Stage 7 reuses Stage 6's artworks.** Its thresholds come from different artworks than its results, but the idea of combining came from the same test set.
- **Training did not improve location.** SIFT still places the crop more precisely in most conditions.

## Credits and licences

- **SSCD:** Pizzi et al., *A Self-Supervised Descriptor for Image Copy Detection*, CVPR 2022 ([code and weights](https://github.com/facebookresearch/sscd-copy-detection), MIT licence).
- **Images:** WikiArt, used here for coursework. It includes copyrighted works, so a commercial version should be retrained on openly licensed images or images Musee has the rights to.
