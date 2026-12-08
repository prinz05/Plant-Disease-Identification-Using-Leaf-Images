# Leaf Doctor – plant disease identification from leaf images

Upload a photo of a leaf and get the likely disease, how sure the model is, where on the leaf it looked, and general care advice. A CNN (EfficientNet-B0, transfer learning) behind a small FastAPI server and a plain HTML/CSS/JS page.

This started as a 2020 notebook project (`training_model.ipynb`, `resnet50_model.ipynb`, kept in this repo). It was rebuilt with a held-out test on real field photos, because the lab-photo accuracy hides how the model does outside the lab.

![Leaf Doctor landing page](docs/screenshot.jpg)

## Results

Two kinds of photos are used on purpose:

- **Lab photos** (PlantVillage): one leaf on a plain background. Easy.
- **Field photos** (PlantDoc): real photos with hands, soil and other leaves in frame. This is the number that matters.

| Model | Trained on | Lab test | **Field test** (222 photos) |
|---|---|---|---|
| MobileNetV2, 1 epoch | lab photos only | 98.0% | **23.9%** |
| MobileNetV2 | lab + PlantDoc train photos | 99.4% | **60.4%** |
| EfficientNet-B0 (live) | lab + PlantDoc train photos | 99.6% | **67.1%** |

- The lab number is **not real-world accuracy**. The lab split is random per image, and PlantVillage has near-duplicate photos, so the lab test is inflated.
- The field test uses PlantDoc `test_clean`, never used for training or for choosing the epoch. The epoch is chosen on 334 held-out PlantDoc train photos.
- 14 of the 236 test photos also appear in PlantDoc train (some with a different label). They are removed on both sides (`field_dupes.txt`, from `find_dupes.py`), leaving 222.
- Data augmentation (crop, flip, rotation, colour jitter, blur) and transfer learning from ImageNet weights are used in every run. Adding real field photos to training is what moved field accuracy from about 24% to about 60%.

### How sure the page says it is

The page shows three levels, set from the confidence on the 222 field photos:

| Level | Confidence | Share of photos | Answers that were right |
|---|---|---|---|
| High | 90% or more | 25% | about 93% |
| High and likely together | 60% or more (healthy needs 90%) | 55% | about 76% |
| Not sure | under 60%, or a healthy answer under 90% | 45% | no diagnosis or treatment advice shown |

A "healthy" answer needs 90% because an unsupported plant tends to come out as a weak "healthy". Without that rule, 73% of photos were answered. On field photos the rule cost answers and did not raise the right-rate.

The cut-offs were read off these same 222 photos, so these rates are a little optimistic for new photos.

## Limits

- **Small test set.** 222 photos: a difference under about 3 points is noise.
- **Phone photos: only a small check so far.** Four photos of a plant outside the 14 crops: before the healthy rule, one came out as "Grape healthy" at 74%; now all four say "not sure". That is 4 photos and tells nothing about disease accuracy. `python eval_field.py --dir my_photos` scores your own (see below).
- **Weak classes.** Tomato leaf (12%), tomato bacterial spot (29%), corn blight and tomato mosaic virus (30%). Most errors are look-alike diseases in the same crop. PlantDoc itself has label noise.
- **Non-leaf photos.** Of 48 non-leaf images (wallpapers, noise, flat colours) none reached "high", but 9 (19%) reached "likely". Fixing this needs training on non-leaf photos.
- **Advice is general guidance, not expert agronomy.** `app/advice.json` has text for 7 diseases plus healthy leaves. Every other disease shows a generic default. Ask a local agriculture extension officer before treating a plant.
- **Heatmap shows attention, not proof.** It marks where the model looked (Grad-CAM).

Tried and not kept: averaging each photo with its mirror image (no gain), and EfficientNet-B2 (level with B0 on validation, stopped).

## Run it

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m uvicorn app.main:app --port 8000
```

Open http://localhost:8000. The server needs a trained model in `model/` (`leaf_model.pt`, `classes.json`, `report.json`). Weights are not in git.

### Train

Get the datasets first (not in git): [PlantVillage](https://github.com/spMohanty/PlantVillage-Dataset) into `PlantVillage-Dataset/` and [PlantDoc](https://github.com/pratikkayal/PlantDoc-Dataset) into `PlantDoc/`. Check each dataset's own licence before reuse.

```powershell
.venv\Scripts\python.exe train.py --data PlantVillage-Dataset/raw/color --extra PlantDoc/train_clean --epochs 8 --arch efficientnet_b0 --out model
```

### Score on field photos

```powershell
.venv\Scripts\python.exe eval_field.py --model model
.venv\Scripts\python.exe eval_field.py --dir my_photos --model model
```

For your own photos, use one folder per class named like the model classes, for example `my_photos/Tomato___Early_blight/leaf1.jpg`. `my_photos/` is git-ignored.

### Checks

```powershell
.venv\Scripts\python.exe test_advice.py
.venv\Scripts\python.exe test_gradcam.py
```

## Files

| File | What it is |
|---|---|
| `train.py` | Fine-tunes the model; picks the best epoch on held-out field photos |
| `arch.py` | Builds MobileNetV2 or EfficientNet; used by training, scoring and the server |
| `eval_field.py` | Scores a model on field photos |
| `find_dupes.py`, `field_dupes.txt` | Finds PlantDoc photos that appear in both train and test |
| `plantdoc_map.py` | Maps PlantDoc folder names to PlantVillage class names |
| `gradcam.py` | Heatmap of where the model looked |
| `app/` | FastAPI server (`POST /predict`) and advice text |
| `web/` | The page (design tokens in `DESIGN.md`) |

Built by [Prince](https://github.com/prinz05).
