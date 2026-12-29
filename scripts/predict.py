"""End-to-end EMFusion inference: image(s) -> detection -> mask -> features -> class.

    python scripts/predict.py IMG_1972.JPG another.jpg \
        --yolo weights/yolo_fish.pt --maskrcnn weights/maskrcnn_fish.pth \
        --classifier runs/small_11/best.pth --save-masks out/

Prints one JSON line per image.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from emfusion.data import prepare_mask  # noqa: E402
from emfusion.features import FEATURE_NAMES, FEATURE_SETS, extract_features  # noqa: E402
from emfusion.models import CLASS_NAMES, EMFusion  # noqa: E402
from emfusion.pipeline import _torch_load, load_detector, load_segmenter, segment  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("images", nargs="+")
    p.add_argument("--yolo", default=os.environ.get("EMFUSION_YOLO_WEIGHTS"))
    p.add_argument("--maskrcnn", default=os.environ.get("EMFUSION_MASKRCNN_WEIGHTS"))
    p.add_argument("--classifier", default=os.environ.get("EMFUSION_CLASSIFIER_WEIGHTS"))
    p.add_argument("--no-detector", action="store_true")
    p.add_argument("--whole-body-curvature2", action="store_true",
                   help="use only if the classifier was trained on features built with this flag")
    p.add_argument("--save-masks", default=None, help="folder to write the refined masks to")
    p.add_argument("--device", default=os.environ.get("EMFUSION_DEVICE", "cuda:0"))
    args = p.parse_args()
    if not args.maskrcnn or not args.classifier or (not args.yolo and not args.no_detector):
        p.error("--maskrcnn, --classifier and --yolo (or --no-detector) are required")

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    segmenter = load_segmenter(args.maskrcnn, device)
    detector = None if args.no_detector else load_detector(args.yolo)
    clf = EMFusion.from_checkpoint(_torch_load(args.classifier)).to(device).eval()
    idx = [FEATURE_NAMES.index(c) for c in FEATURE_SETS[clf.config["num_features"]]]
    if args.save_masks:
        os.makedirs(args.save_masks, exist_ok=True)

    for path in args.images:
        mask, box = segment(path, segmenter, device, detector)
        feats = extract_features(mask, whole_body_curvature2=args.whole_body_curvature2)
        mask_u8 = mask.astype(np.uint8)
        if args.save_masks:
            Image.fromarray(mask_u8).save(
                os.path.join(args.save_masks, os.path.splitext(os.path.basename(path))[0] + ".png"))

        # same tensor the training dataset produces from the saved PNG
        x = prepare_mask(mask_u8, clf.config["preprocess"]).unsqueeze(0).to(device)
        f = torch.tensor([[feats[i] for i in idx]], dtype=torch.float32, device=device)
        with torch.no_grad():
            prob = torch.softmax(clf(x, f), 1)[0].cpu().numpy()
        k = int(prob.argmax())
        print(json.dumps({
            "image": path,
            "prediction": CLASS_NAMES[k],
            "label": k,
            "probabilities": dict(zip(CLASS_NAMES, np.round(prob.astype(float), 4).tolist())),
            "box": None if box is None else [int(v) for v in box],
            "features": {n: round(float(v), 6) for n, v in zip(FEATURE_NAMES, feats)},
        }, ensure_ascii=False))


if __name__ == "__main__":
    main()
