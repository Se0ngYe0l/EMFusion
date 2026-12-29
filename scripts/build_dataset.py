"""Run Stages 1-2 over a labelled image folder and write the Stage 3 dataset.

Input: a CSV with at least ``name`` (image file name) and ``target`` columns;
any other columns (rCF, fish_id, ...) are carried over. Output::

    <out>/masks/<stem>.png      refined binary mask (0/255, 900x1200)
    <out>/<csv basename>        name (= mask file), image, the input columns, 11 features

    python scripts/build_dataset.py --labels labels/train.csv --images raw_images \
        --yolo weights/yolo_fish.pt --maskrcnn weights/maskrcnn_fish.pth --out data
    python scripts/build_dataset.py --labels labels/test.csv ...   # same --out

--no-detector skips Stage 1 (the "without detection" case of Fig. 9).
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from emfusion.features import FEATURE_NAMES, extract_features  # noqa: E402
from emfusion.pipeline import load_detector, load_segmenter, segment  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--labels", required=True, help="CSV with name,target[,...]")
    p.add_argument("--images", required=True, help="folder holding the images named in --labels")
    p.add_argument("--yolo", default=os.environ.get("EMFUSION_YOLO_WEIGHTS"))
    p.add_argument("--maskrcnn", default=os.environ.get("EMFUSION_MASKRCNN_WEIGHTS"))
    p.add_argument("--no-detector", action="store_true")
    p.add_argument("--whole-body-curvature2", action="store_true",
                   help="fit Curvature2 over the whole upper contour")
    p.add_argument("--out", required=True)
    p.add_argument("--device", default=os.environ.get("EMFUSION_DEVICE", "cuda:0"))
    args = p.parse_args()
    if args.maskrcnn is None or (args.yolo is None and not args.no_detector):
        p.error("--maskrcnn and --yolo (or --no-detector) are required")

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    segmenter = load_segmenter(args.maskrcnn, device)
    detector = None if args.no_detector else load_detector(args.yolo)

    labels = pd.read_csv(args.labels)
    mask_dir = os.path.join(args.out, "masks")
    os.makedirs(mask_dir, exist_ok=True)

    rows, failed = [], []
    for _, r in tqdm(labels.iterrows(), total=len(labels)):
        try:
            mask, box = segment(os.path.join(args.images, r["name"]), segmenter, device, detector)
            feats = extract_features(mask, whole_body_curvature2=args.whole_body_curvature2)
        except Exception as e:  # keep going; report at the end
            failed.append((r["name"], repr(e)))
            continue
        mask_name = os.path.splitext(r["name"])[0] + ".png"
        Image.fromarray(mask.astype(np.uint8)).save(os.path.join(mask_dir, mask_name))
        rows.append({**r.to_dict(), "image": r["name"], "name": mask_name,
                     "detected": box is not None, **dict(zip(FEATURE_NAMES, feats))})

    out_csv = os.path.join(args.out, os.path.basename(args.labels))
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"wrote {len(rows)} rows to {out_csv}")
    if failed:
        print(f"{len(failed)} image(s) failed:")
        for name, err in failed:
            print(f"  {name}: {err}")


if __name__ == "__main__":
    main()
