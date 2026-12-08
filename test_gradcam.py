"""Heatmap is a valid 224x224 image that is not flat. Run: python test_gradcam.py"""
import base64, io, json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from app.main import load_model, tf
import app.main as m
from gradcam import heatmap_png

load_model()
img = Image.open(next(Path("PlantVillage-Dataset/raw/color/Tomato___Early_blight").iterdir())).convert("RGB")
x = tf(img).unsqueeze(0)
idx = m.model(x).argmax().item()
uri = heatmap_png(m.model, x, idx, img)
out = Image.open(io.BytesIO(base64.b64decode(uri.split(",")[1])))
assert out.size == (224, 224) and np.asarray(out).std() > 10
assert not any(p.grad is not None for p in m.model.parameters())  # no weight gradients were stored
Path("_heat.jpg").write_bytes(base64.b64decode(uri.split(",")[1]))
print("ok")
