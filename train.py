"""Fine-tune MobileNetV2 on a folder of leaf images (one subfolder per class).

Usage:
    python train.py --data PlantVillage-Dataset/raw/color --epochs 8

Outputs (in ./model): leaf_model.pt, classes.json, report.json
"""
import argparse, json, os, random
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import ConcatDataset, DataLoader, Subset
from torchvision import datasets, models, transforms

from arch import ARCHS, build
from plantdoc_map import MAP

SEED = 42
# Same picture in PlantDoc train and test: skipped on both sides (made by find_dupes.py).
DUPES = set(Path("field_dupes.txt").read_text().splitlines()) if Path("field_dupes.txt").exists() else set()


class FieldPhotos(datasets.ImageFolder):
    """PlantDoc-style folders, labelled with the PlantVillage class indices."""
    def __init__(self, root, tf, classes):
        self._pv = classes
        super().__init__(root, tf)
        self.samples = [s for s in self.samples if Path(s[0]).as_posix() not in DUPES]
        self.targets = [t for _, t in self.samples]

    def find_classes(self, d):
        names = sorted(n for n in os.listdir(d) if n in MAP)
        return self._pv, {n: self._pv.index(MAP[n]) for n in names}


def split_indices(targets, val=0.1, test=0.1):
    """Seeded, stratified split so every run gives the same train/val/test."""
    rng = random.Random(SEED)
    by_class = {}
    for i, t in enumerate(targets):
        by_class.setdefault(t, []).append(i)
    tr_idx, va_idx, te_idx = [], [], []
    for idx in by_class.values():
        rng.shuffle(idx)
        n_val, n_test = int(len(idx) * val), int(len(idx) * test)
        va_idx += idx[:n_val]
        te_idx += idx[n_val:n_val + n_test]
        tr_idx += idx[n_val + n_test:]
    return tr_idx, va_idx, te_idx


def make_loaders(data_dir, batch, extra=None, repeat=5):
    # Augmentation mimics field conditions: crop, rotation, lighting, blur.
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.6, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(25),
        transforms.ColorJitter(0.3, 0.3, 0.3, 0.05),
        transforms.RandomApply([transforms.GaussianBlur(5)], p=0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize(256), transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    train_ds = datasets.ImageFolder(data_dir, train_tf)
    eval_ds = datasets.ImageFolder(data_dir, eval_tf)
    tr, va, te = split_indices(train_ds.targets)
    mk = lambda ds, idx, shuf: DataLoader(Subset(ds, idx), batch, shuffle=shuf, num_workers=2)
    train_dl = mk(train_ds, tr, True)
    field_val_dl = None
    if extra:  # real field photos, repeated so they are not drowned out by the lab photos
        field = FieldPhotos(extra, train_tf, train_ds.classes)
        # 15% of the field photos are held back to choose the best epoch: lab photos are too easy for that.
        f_tr, f_va, _ = split_indices(field.targets, val=0.15, test=0)
        field_eval = FieldPhotos(extra, eval_tf, train_ds.classes)
        field_val_dl = mk(field_eval, f_va, False)
        print(f"extra field photos: {len(f_tr)} train x{repeat}, {len(f_va)} validation")
        train_dl = DataLoader(ConcatDataset([Subset(train_ds, tr)] + [Subset(field, f_tr)] * repeat),
                              batch, shuffle=True, num_workers=2)
    return train_ds.classes, train_dl, mk(eval_ds, va, False), mk(eval_ds, te, False), field_val_dl


def evaluate(model, loader, device):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for x, y in loader:
            pred = model(x.to(device)).argmax(1).cpu()
            correct += (pred == y).sum().item()
            total += len(y)
    return correct / total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--out", default="model")
    ap.add_argument("--extra", help="folder of field photos (PlantDoc train) to add to training")
    ap.add_argument("--extra-repeat", type=int, default=5)
    ap.add_argument("--arch", default="mobilenet_v2", choices=list(ARCHS))
    a = ap.parse_args()

    torch.manual_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    classes, train_dl, val_dl, test_dl, field_val_dl = make_loaders(a.data, a.batch, a.extra, a.extra_repeat)

    model = build(a.arch, len(classes), pretrained=True).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)
    best, out = 0.0, Path(a.out)
    out.mkdir(exist_ok=True)

    for ep in range(a.epochs):
        model.train()
        for x, y in train_dl:
            opt.zero_grad()
            loss_fn(model(x.to(device)), y.to(device)).backward()
            opt.step()
        lab = evaluate(model, val_dl, device)
        acc = evaluate(model, field_val_dl, device) if field_val_dl else lab  # best epoch = best on field photos
        print(f"epoch {ep + 1}/{a.epochs}  lab_val={lab:.4f}  select_val={acc:.4f}")
        if acc > best:
            best = acc
            torch.save(model.state_dict(), out / "leaf_model.pt")

    model.load_state_dict(torch.load(out / "leaf_model.pt"))
    test_acc = evaluate(model, test_dl, device)
    (out / "classes.json").write_text(json.dumps(classes, indent=2))
    (out / "report.json").write_text(json.dumps(
        {"select_val_acc": best, "lab_test_acc": test_acc, "classes": len(classes), "seed": SEED, "arch": a.arch}, indent=2))
    print(f"best val={best:.4f}  test={test_acc:.4f}")


if __name__ == "__main__":
    main()
