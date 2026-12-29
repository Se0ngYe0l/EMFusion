"""Stage 3 classifier: image encoder + non-image encoder + modality fusion (Fig. 5).

Checkpoints are dicts with ``img`` / ``meta`` / ``clf`` state dicts and a ``config``.

Sizes (from Fig. 5):

    ======  ===========  ====================  =================
    size    image conv2  non-image FC layers   fusion FC layers
    ======  ===========  ====================  =================
    small   64           32, 64                256, 512
    base    128          32, 128               512, 256
    large   256          32, 128, 256          1024, 512, 256
    ======  ===========  ====================  =================
"""
import torch
import torch.nn as nn

SIZES = {
    "small": dict(img_ch=64, meta=[32, 64], fusion=[256, 512]),
    "base": dict(img_ch=128, meta=[32, 128], fusion=[512, 256]),
    "large": dict(img_ch=256, meta=[32, 128, 256], fusion=[1024, 512, 256]),
}
MODALITIES = ("fusion", "image", "meta")
NUM_CLASSES = 3
CLASS_NAMES = ["Normal", "Emaciated", "Severely Emaciated"]


def image_encoder(out_ch):
    return nn.Sequential(
        nn.Conv2d(1, 32, (7, 7), (2, 2), (3, 3), bias=False),
        nn.BatchNorm2d(32),
        nn.ReLU(),
        nn.MaxPool2d(3, 2, 1, 1),
        nn.Conv2d(32, out_ch, kernel_size=3, stride=1, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d((1, 1)),
    )


def meta_encoder(in_dim, dims, dropout=0.2):
    layers, prev = [], in_dim
    for i, d in enumerate(dims):
        layers += [nn.Linear(prev, d), nn.BatchNorm1d(d), nn.ReLU()]
        # small/base: one dropout at the end; large: after every layer but the first (Fig. 5)
        if i == len(dims) - 1 or (len(dims) > 2 and i > 0):
            layers.append(nn.Dropout(p=dropout))
        prev = d
    return nn.Sequential(*layers)


def fusion_head(in_dim, dims, dropout=0.1):
    layers, prev = [], in_dim
    for d in dims:
        layers += [nn.Linear(prev, d), nn.BatchNorm1d(d), nn.ReLU(), nn.Dropout(dropout)]
        prev = d
    layers.append(nn.Linear(prev, NUM_CLASSES))
    return nn.Sequential(*layers)


class EMFusion(nn.Module):
    """``modality``: 'fusion' (EMFusion), 'image' (Image Only) or 'meta' (Non-Image Feature only)."""

    def __init__(self, num_features=11, size="small", modality="fusion", fusion_dropout=0.1,
                 preprocess="paper"):
        super().__init__()
        if size not in SIZES:
            raise ValueError(f"size must be one of {list(SIZES)}")
        if modality not in MODALITIES:
            raise ValueError(f"modality must be one of {MODALITIES}")
        cfg = SIZES[size]
        # preprocess: how masks are prepared for this model (see emfusion/data.py);
        # stored so evaluation / inference use the same input as training.
        self.config = dict(num_features=num_features, size=size, modality=modality,
                           fusion_dropout=fusion_dropout, preprocess=preprocess)
        self.modality = modality

        in_dim = 0
        if modality in ("fusion", "image"):
            self.img = image_encoder(cfg["img_ch"])
            in_dim += cfg["img_ch"]
        if modality in ("fusion", "meta"):
            self.meta = meta_encoder(num_features, cfg["meta"])
            in_dim += cfg["meta"][-1]
        self.clf = fusion_head(in_dim, cfg["fusion"], fusion_dropout)

    def forward(self, mask, features):
        parts = []
        if self.modality in ("fusion", "image"):
            parts.append(self.img(mask).flatten(1))
        if self.modality in ("fusion", "meta"):
            parts.append(self.meta(features))
        return self.clf(torch.cat(parts, dim=1))

    def checkpoint(self, **extra):
        ckpt = {"config": self.config, "clf": self.clf.state_dict(), **extra}
        if hasattr(self, "img"):
            ckpt["img"] = self.img.state_dict()
        if hasattr(self, "meta"):
            ckpt["meta"] = self.meta.state_dict()
        return ckpt

    @classmethod
    def from_checkpoint(cls, ckpt, **overrides):
        """Build from a checkpoint dict: defaults <- stored ``config`` <- ``overrides``."""
        cfg = {"num_features": 11, "size": "small", "modality": "fusion", "preprocess": "paper",
               **ckpt.get("config", {}), **overrides}
        model = cls(**cfg)
        model.clf.load_state_dict(ckpt["clf"])
        if hasattr(model, "img"):
            model.img.load_state_dict(ckpt["img"])
        if hasattr(model, "meta"):
            model.meta.load_state_dict(ckpt["meta"])
        return model
