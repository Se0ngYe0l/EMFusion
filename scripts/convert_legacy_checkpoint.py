"""Convert a classifier saved as three pickled nn.Sequential modules into one EMFusion checkpoint.

    python scripts/convert_legacy_checkpoint.py \
        --img cls_11feat_split_v1_img.pth --table cls_11feat_split_v1_table.pth \
        --fusion cls_11feat_split_v1_fusion.pth --out weights/emfusion_small_11.pth

Size and feature count are inferred from the layer shapes. Loading pickled
modules runs code from the file, so only convert files you trust.
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from emfusion.models import SIZES, EMFusion  # noqa: E402
from emfusion.pipeline import _torch_load  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--img", required=True)
    p.add_argument("--table", required=True)
    p.add_argument("--fusion", required=True)
    p.add_argument("--preprocess", default="paper", choices=["paper", "full"])
    p.add_argument("--out", required=True)
    args = p.parse_args()

    img, table, fusion = (_torch_load(f) for f in (args.img, args.table, args.fusion))
    img_ch = img[4].out_channels
    size = next(k for k, v in SIZES.items() if v["img_ch"] == img_ch)
    num_features = table[0].in_features
    ckpt = {"img": img.state_dict(), "meta": table.state_dict(), "clf": fusion.state_dict()}

    model = EMFusion.from_checkpoint(ckpt, num_features=num_features, size=size, preprocess=args.preprocess)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    torch.save(model.checkpoint(source=[os.path.basename(f) for f in (args.img, args.table, args.fusion)]),
               args.out)
    print(f"saved {args.out}: {model.config}")


if __name__ == "__main__":
    main()
