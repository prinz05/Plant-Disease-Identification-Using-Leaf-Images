"""Lists PlantDoc train/test photos that are the same picture (perceptual hash), so both copies can be skipped.
Writes field_dupes.txt. Re-run only if the PlantDoc folders change."""
from pathlib import Path
import numpy as np
from PIL import Image

def dhash(p):
    a = np.asarray(Image.open(p).convert("L").resize((9, 8), Image.LANCZOS), dtype=np.int16)
    return (a[:, 1:] > a[:, :-1]).flatten()

def load(root):
    out = []
    for p in sorted(Path(root).rglob("*")):
        if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"):
            try: out.append((p.as_posix(), dhash(p)))
            except Exception: pass
    return out

tr, te = load("PlantDoc/train_clean"), load("PlantDoc/test_clean")
T = np.array([h for _, h in tr])
skip = set()
for p, h in te:
    d = (T != h).sum(1)
    for j in np.where(d <= 6)[0]:   # every train copy, not just the closest
        skip.update([p, tr[j][0]])
Path("field_dupes.txt").write_text("\n".join(sorted(skip)) + "\n")
print(len(skip), "paths written to field_dupes.txt")
