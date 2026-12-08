"""Grad-CAM: which part of the photo pushed the model towards its answer. Works for the MobileNet and EfficientNet models."""
import base64, io

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

crop = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224)])  # same view the model gets


def heatmap_png(model, x, class_idx, img):
    """x: normalised 1x3x224x224 tensor of `img`. Returns a base64 PNG of the cropped photo with the heat overlaid."""
    feats = {}
    h = model.features[-1].register_forward_hook(lambda m, i, o: feats.update(a=o))
    try:
        logit = model(x)[0, class_idx]
    finally:
        h.remove()
    grad, = torch.autograd.grad(logit, feats["a"])  # gradients w.r.t. the last feature map only, not the weights
    cam = torch.relu((grad.mean((2, 3), keepdim=True) * feats["a"]).sum(1, keepdim=True))
    cam = torch.nn.functional.interpolate(cam, size=(224, 224), mode="bilinear", align_corners=False)[0, 0].detach().numpy()
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    r, g, b = (np.clip(1.5 - np.abs(4 * cam - k), 0, 1) for k in (3, 2, 1))  # blue -> green -> red
    base = np.asarray(crop(img), dtype=np.float32)
    a = (0.6 * cam)[..., None]
    out = base * (1 - a) + np.stack([r, g, b], -1) * 255 * a
    buf = io.BytesIO()
    Image.fromarray(out.astype(np.uint8)).save(buf, "JPEG", quality=80)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
