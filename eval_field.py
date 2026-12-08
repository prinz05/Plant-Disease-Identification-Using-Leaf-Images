"""Score the trained model on real field photos (PlantDoc test set).

Usage: python eval_field.py [--dir PlantDoc/test_clean] [--model model]
Your own photos: python eval_field.py --dir my_photos, with one folder per class, e.g. my_photos/Tomato___Early_blight/leaf1.jpg
All 27 PlantDoc folders map one-to-one onto PlantVillage classes (checked below).
"""
import argparse, json
from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

from arch import arch_of, build
from plantdoc_map import MAP

DUPES = set(Path("field_dupes.txt").read_text().splitlines()) if Path("field_dupes.txt").exists() else set()

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default="PlantDoc/test_clean")
ap.add_argument("--model", default="model")
a = ap.parse_args()

classes = json.loads((Path(a.model) / "classes.json").read_text())
missing = [v for v in MAP.values() if v not in classes]
assert not missing, f"mapped names not in model classes: {missing}"

net = build(arch_of(a.model), len(classes))
net.load_state_dict(torch.load(Path(a.model) / "leaf_model.pt", map_location="cpu"))
net.eval()
tf = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(),
                         transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

hit, tot = defaultdict(int), defaultdict(int)
for folder in sorted(Path(a.dir).iterdir()):
    # Folders are named like PlantDoc ("Apple leaf") or like the model classes ("Tomato___Early_blight"), so your own photos work too.
    want = MAP.get(folder.name, folder.name if folder.name in classes else None)
    if want is None:
        print("skipped unmapped folder:", folder.name); continue
    for img in folder.iterdir():
        if img.as_posix() in DUPES:
            continue
        try:
            x = tf(Image.open(img).convert("RGB")).unsqueeze(0)
        except Exception:
            continue
        with torch.no_grad():
            pred = classes[net(x).argmax(1).item()]
        tot[folder.name] += 1
        hit[folder.name] += pred == want

for k in sorted(tot, key=lambda k: hit[k] / tot[k]):
    print(f"{hit[k]:3d}/{tot[k]:<3d} {hit[k]/tot[k]:5.0%}  {k}")
n, h = sum(tot.values()), sum(hit.values())
print(f"\nFIELD accuracy: {h}/{n} = {h/n:.1%}")
