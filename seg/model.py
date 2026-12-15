"""Model and loss construction."""
from __future__ import annotations

import io

import torch
import torch.nn as nn
import torch.nn.functional as F

from .weights import approved_digest, verified_bytes, weight_path

IGNORE = 255


def build_model(cfg: dict, n_classes: int) -> nn.Module:
    m = cfg["model"]
    digest = approved_digest(m, cfg.get("weight_inventory", {}))
    if m["arch"] == "TinySmoke":
        # Offline CPU smoke tests only. No pretrained weights or SMP required.
        return nn.Sequential(nn.Conv2d(3, 4, 3, padding=1), nn.ReLU(), nn.Conv2d(4, n_classes, 1))
    import segmentation_models_pytorch as smp
    # Always construct offline. Even the SMP ImageNet cache can silently fall back to a download.
    arch = "Unet" if m["arch"] == "AttentionUnet" else m["arch"]
    model = smp.create_model(arch, encoder_name=m["encoder"], encoder_weights=None,
                             in_channels=3, classes=n_classes)
    if m["arch"] == "AttentionUnet":
        from .attention import AttentionDecoder
        model.decoder = AttentionDecoder(model.decoder, model.encoder.out_channels)
        model.name = f"attention-unet-{m['encoder']}"
    if digest is not None:
        path = weight_path(m["encoder"], m["encoder_weights"])
        load_encoder(model.encoder, verified_bytes(path, digest))
    return model


def load_encoder(encoder: nn.Module, data: bytes) -> None:
    """Strictly load an offline torchvision-style ResNet checkpoint. No pickle fallback."""
    obj = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    state = obj.get("state_dict", obj) if isinstance(obj, dict) else None
    if not isinstance(state, dict) or not state:
        raise ValueError("Expected an encoder state_dict")
    cleaned = {}
    for name, value in state.items():
        if not isinstance(name, str) or not isinstance(value, torch.Tensor):
            raise ValueError("Encoder state_dict entries must be named tensors")
        name = name.removeprefix("module.")
        if name.startswith(("fc.", "classifier.", "last_linear.")):
            continue
        if name in cleaned:
            raise ValueError(f"Duplicate checkpoint tensor {name}")
        if value.device.type != "cpu" or value.layout != torch.strided or value.is_quantized:
            raise ValueError(f"Unsupported checkpoint tensor {name}")
        if value.is_floating_point() and not torch.isfinite(value).all():
            raise ValueError(f"Nonfinite checkpoint tensor {name}")
        cleaned[name] = value
    # Bypass encoder overrides which discard the return value or silently drop keys.
    nn.Module.load_state_dict(encoder, cleaned, strict=True)


class Combined(nn.Module):
    def __init__(self, parts):
        super().__init__()
        self.parts = nn.ModuleList([p for p, _ in parts])
        self.w = [w for _, w in parts]

    def forward(self, logits, target):
        return sum(w * p(logits, target) for p, w in zip(self.parts, self.w))


class CE(nn.Module):
    def __init__(self, class_weights=None):
        super().__init__()
        self.register_buffer("cw", torch.tensor(class_weights, dtype=torch.float32) if class_weights else None,
                             persistent=False)

    def forward(self, logits, target):
        return F.cross_entropy(logits, target, weight=self.cw, ignore_index=IGNORE)


class SmokeDice(nn.Module):
    """Two-class soft Dice for the offline mock experiments."""
    def forward(self, logits, target):
        valid = target != IGNORE
        probs = logits.softmax(1) * valid[:, None]
        gt = F.one_hot(target.masked_fill(~valid, 0), 2).movedim(-1, 1) * valid[:, None]
        dims = (0, 2, 3)
        return 1 - ((2 * (probs * gt).sum(dims) + 1e-6) / ((probs + gt).sum(dims) + 1e-6)).mean()


def build_loss(cfg: dict) -> nn.Module:
    l = cfg["loss"]
    name, w2 = l["name"], float(l.get("dice_weight", 0.5))
    ce = CE(l.get("class_weights"))
    if name == "ce":
        return ce
    if cfg["model"]["arch"] == "TinySmoke":
        if name == "dice":
            return SmokeDice()
        if name == "ce_dice":
            return Combined([(ce, 1 - w2), (SmokeDice(), w2)])
        raise ValueError("TinySmoke supports only ce, dice and ce_dice")
    import segmentation_models_pytorch as smp
    dice = smp.losses.DiceLoss("multiclass", ignore_index=IGNORE)
    lov = smp.losses.LovaszLoss("multiclass", ignore_index=IGNORE)
    if name == "dice":
        return dice
    if name == "ce_dice":
        return Combined([(ce, 1 - w2), (dice, w2)])
    if name == "focal":
        return smp.losses.FocalLoss("multiclass", ignore_index=IGNORE)
    if name == "lovasz":
        return lov
    if name == "ce_lovasz":
        return Combined([(ce, 1 - w2), (lov, w2)])
    raise ValueError(f"unknown loss {name}")
