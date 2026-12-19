"""
===============================================================
  SKIN AGENT - Modèle CNN (Transfer Learning)
  Backbone par défaut : EfficientNet-B0 (configurable)
===============================================================
"""

import torch
import torch.nn as nn
from torchvision import models


def build_cnn(
    num_classes: int = 7,
    backbone: str = "efficientnet_b0",
    pretrained: bool = True,
    freeze_base: bool = False,
) -> nn.Module:
    """Construit un modèle CNN de classification d'images."""
    if backbone == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        if freeze_base:
            for param in model.features.parameters():
                param.requires_grad = False
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, num_classes)
        return model

    if backbone == "resnet50":
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        model = models.resnet50(weights=weights)
        if freeze_base:
            for name, param in model.named_parameters():
                if not name.startswith("fc."):
                    param.requires_grad = False
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
        return model

    if backbone == "mobilenet_v3_small":
        weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v3_small(weights=weights)
        if freeze_base:
            for param in model.features.parameters():
                param.requires_grad = False
        in_features = model.classifier[3].in_features
        model.classifier[3] = nn.Linear(in_features, num_classes)
        return model

    raise ValueError(f"Backbone non supporté : {backbone}")
