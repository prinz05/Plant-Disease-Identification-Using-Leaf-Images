"""One place that builds the classifier, so train.py, eval_field.py and the server agree."""
import json
from pathlib import Path

import torch.nn as nn
from torchvision import models

ARCHS = {
    "mobilenet_v2": (models.mobilenet_v2, models.MobileNet_V2_Weights),
    "efficientnet_b0": (models.efficientnet_b0, models.EfficientNet_B0_Weights),
    "efficientnet_b2": (models.efficientnet_b2, models.EfficientNet_B2_Weights),
}


def build(name, n_classes, pretrained=False):
    fn, weights = ARCHS[name]
    m = fn(weights=weights.DEFAULT if pretrained else None)
    m.classifier[1] = nn.Linear(m.classifier[1].in_features, n_classes)
    return m


def arch_of(model_dir):
    """Models trained before this file existed have no 'arch' in report.json: they are MobileNetV2."""
    r = Path(model_dir) / "report.json"
    return json.loads(r.read_text()).get("arch", "mobilenet_v2") if r.exists() else "mobilenet_v2"
