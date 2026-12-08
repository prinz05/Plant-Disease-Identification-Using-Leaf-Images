"""FastAPI server: POST /predict with an image, get top-3 diagnoses + advice."""
import io, json, sys
from pathlib import Path

import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps
from torchvision import transforms

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from arch import arch_of, build  # noqa: E402
from gradcam import heatmap_png  # noqa: E402
MODEL_DIR = ROOT / "model"
# Measured on 222 held-out field photos (PlantDoc): at >=0.90 about 93% of answers were right (25% of photos),
# at >=0.60 about 76% (73% of photos). Below 0.60 we say "not sure" instead of guessing.
CONFIDENCE_HIGH = 0.90
CONFIDENCE_FLOOR = 0.60
# An unsupported plant tends to come out as a weak "healthy", which is the worst wrong answer, so healthy needs the high bar.
# Cost on 222 field photos: answers fall from 73% to 55% of photos; the right-rate stays about 76%.
HEALTHY_FLOOR = 0.90
MAX_BYTES = 8 * 1024 * 1024

app = FastAPI(title="Leaf Doctor")
tf = transforms.Compose([
    transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

classes, model = [], None
advice = json.loads((Path(__file__).parent / "advice.json").read_text(encoding="utf8"))


def load_model():
    global classes, model
    classes = json.loads((MODEL_DIR / "classes.json").read_text())
    m = build(arch_of(MODEL_DIR), len(classes))
    m.load_state_dict(torch.load(MODEL_DIR / "leaf_model.pt", map_location="cpu"))
    model = m.eval()


@app.on_event("startup")
def startup():
    if (MODEL_DIR / "leaf_model.pt").exists():
        load_model()


def advice_for(name):
    return advice.get(name) or advice["_healthy" if name.endswith("___healthy") else "_default"]


def level_for(name, conf):
    floor = HEALTHY_FLOOR if name.endswith("___healthy") else CONFIDENCE_FLOOR
    return "high" if conf >= CONFIDENCE_HIGH else "likely" if conf >= floor else "unsure"


def pretty(name):
    crop, _, disease = name.partition("___")
    return crop.replace("_", " "), disease.replace("_", " ")


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if model is None:
        raise HTTPException(503, "Model not trained yet. Run train.py first.")
    data = await file.read()
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Image too large (max 8 MB).")
    try:
        img = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")  # phones store rotation as a flag
    except Exception:
        raise HTTPException(400, "That file is not a readable image.")
    x = tf(img).unsqueeze(0)
    with torch.no_grad():
        probs = model(x).softmax(1)[0]
    top = probs.topk(3)
    results = []
    for p, i in zip(top.values.tolist(), top.indices.tolist()):
        crop, disease = pretty(classes[i])
        results.append({"crop": crop, "disease": disease, "confidence": round(p, 4),
                        "advice": advice_for(classes[i])})
    top1 = results[0]["confidence"]
    level = level_for(classes[top.indices[0].item()], top1)
    return {"level": level, "results": results, "heatmap": heatmap_png(model, x, top.indices[0].item(), img)}


app.mount("/", StaticFiles(directory=ROOT / "web", html=True), name="web")
