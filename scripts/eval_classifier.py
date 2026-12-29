"""Evaluate a Stage 3 checkpoint on test.csv: macro precision / recall / F1 and the Fig. 8 confusion matrix.

    python scripts/eval_classifier.py --ckpt runs/small_11/best.pth --data-root data

Checkpoints without a "config" key load as Small / fusion / paper preprocessing;
--features / --size / --modality / --preprocess override this.
"""
import argparse
import json
import os
import sys

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from emfusion.data import EmaciationDataset  # noqa: E402
from emfusion.metrics import classification_metrics, save_confusion_matrix  # noqa: E402
from emfusion.models import CLASS_NAMES, SIZES, EMFusion  # noqa: E402
from emfusion.pipeline import _torch_load  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--data-root", default=os.environ.get("EMFUSION_DATA_ROOT", "./data"))
    p.add_argument("--mask-dir", default=None, help="default: <data-root>/masks")
    p.add_argument("--csv", default=None, help="default: <data-root>/test.csv")
    p.add_argument("--features", type=int, default=None, choices=[5, 8, 11])
    p.add_argument("--size", default=None, choices=list(SIZES))
    p.add_argument("--modality", default=None, choices=["fusion", "image", "meta"])
    p.add_argument("--preprocess", default=None, choices=["paper", "full"],
                   help="override the checkpoint's mask preprocessing (default: the checkpoint's)")
    p.add_argument("--save-dir", default=None, help="default: the checkpoint's directory")
    p.add_argument("--device", default=os.environ.get("EMFUSION_DEVICE", "cuda:0"))
    args = p.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    overrides = {k: v for k, v in (("num_features", args.features), ("size", args.size),
                                   ("modality", args.modality),
                                   ("preprocess", args.preprocess)) if v is not None}
    model = EMFusion.from_checkpoint(_torch_load(args.ckpt), **overrides).to(device).eval()
    nf = model.config["num_features"]

    ds = EmaciationDataset(args.csv or os.path.join(args.data_root, "test.csv"),
                           args.mask_dir or os.path.join(args.data_root, "masks"), nf,
                           model.config["preprocess"])
    ys, ps = [], []
    with torch.no_grad():
        for mask, feats, y in DataLoader(ds, batch_size=16):
            ps += model(mask.to(device), feats.to(device)).argmax(1).cpu().tolist()
            ys += y.tolist()
    m = classification_metrics(ys, ps)

    print(f"model: {model.config}")
    print(f"n={len(ys)}  accuracy={m['accuracy']:.4f}  precision={m['precision']:.4f}  "
          f"recall={m['recall']:.4f}  f1={m['f1']:.4f}")
    print("confusion matrix (rows = true, cols = predicted):")
    for name, row in zip(CLASS_NAMES, m["confusion_matrix"]):
        print(f"  {name:<20s} {row}")

    save_dir = args.save_dir or os.path.dirname(os.path.abspath(args.ckpt))
    os.makedirs(save_dir, exist_ok=True)
    save_confusion_matrix(m["confusion_matrix"], CLASS_NAMES, os.path.join(save_dir, "confusion_matrix.png"))
    with open(os.path.join(save_dir, "eval_metrics.json"), "w") as f:
        json.dump(m, f, indent=2)


if __name__ == "__main__":
    main()
