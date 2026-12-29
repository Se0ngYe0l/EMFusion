"""Stage 1 (YOLO v8 detection) + Stage 2 (Mask R-CNN segmentation) + mask refinement.

The image is resized to 1200x900 (W x H). YOLO finds the fish, the box is padded
by 50 px horizontally and 100 px vertically, everything outside it is blacked
out, and Mask R-CNN segments the result. The highest-scoring instance mask is
binarised and closed with a 100x100 rectangular structuring element (Eq. 1-3).
If YOLO finds nothing, Mask R-CNN runs on the full resized image (as in Fig. 9b).
"""
from collections import OrderedDict

import cv2
import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image, ImageOps
from torchvision import transforms
from torchvision.models.detection import maskrcnn_resnet50_fpn

IMG_W, IMG_H = 1200, 900
BOX_PAD_X, BOX_PAD_Y = 50, 100
YOLO_CONF = 0.7
CLOSE_KERNEL = 100


def _torch_load(path, map_location="cpu"):
    try:  # torch>=2.6 defaults to weights_only=True, which rejects these checkpoints
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:  # torch<1.13 has no weights_only
        return torch.load(path, map_location=map_location)


def _rename_new_to_old(state_dict):
    """Map torchvision>=0.13 Mask R-CNN keys to the torchvision<0.13 layout."""
    out, cnt_w, cnt_b = OrderedDict(), 0, 0
    for n, v in state_dict.items():
        if "backbone.fpn.inner_blocks" in n or "backbone.fpn.layer_blocks" in n:
            n = n.replace("0.w", "w").replace("0.b", "b")
        if "rpn.head.conv" in n:
            n = n.replace("0.0.w", "w").replace("0.0.b", "b")
        if "roi_heads.mask_head" in n and "weight" in n:
            n = n.replace(f"{cnt_w}.0", f"mask_fcn{cnt_w + 1}")
            cnt_w += 1
        if "roi_heads.mask_head" in n and "bias" in n:
            n = n.replace(f"{cnt_b}.0", f"mask_fcn{cnt_b + 1}")
            cnt_b += 1
        out[n] = v
    return out


def load_segmenter(ckpt_path, device):
    """Mask R-CNN R50-FPN, 2 classes. Accepts checkpoints from either torchvision layout."""
    try:
        model = maskrcnn_resnet50_fpn(weights=None, weights_backbone=None, num_classes=2)
    except TypeError:  # torchvision<0.13
        model = maskrcnn_resnet50_fpn(pretrained=False, pretrained_backbone=False, num_classes=2)
    ckpt = _torch_load(ckpt_path)
    state = ckpt.get("model", ckpt)
    try:
        model.load_state_dict(state)
    except RuntimeError:
        model.load_state_dict(_rename_new_to_old(state))
    return model.to(device).eval()


def load_detector(weights):
    from ultralytics import YOLO
    return YOLO(weights)


def detect(detector, img, device):
    """Best YOLO box [x1, y1, x2, y2] on a 1200x900 PIL image, or None."""
    boxes = detector.predict(img, conf=YOLO_CONF, device=device, verbose=False)[0].boxes
    if len(boxes) == 0:
        return None
    return boxes[0].xyxy.detach().cpu().numpy().astype(np.int64)[0]


def close_mask(binary):
    """Morphological closing (dilation then erosion) of a {0,1} float mask -> {0,255}."""
    img = cv2.copyMakeBorder(binary, 10, 10, 100, 100, cv2.BORDER_CONSTANT)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (CLOSE_KERNEL, CLOSE_KERNEL))
    return cv2.morphologyEx(img, cv2.MORPH_CLOSE, kernel)[10:-10, 100:-100] * 255


@torch.no_grad()
def segment(path, segmenter, device, detector=None):
    """Run Stages 1-2 on an image file.

    Returns ``(mask, box)``: ``mask`` is a float32 HxW (900x1200) array with
    values {0, 255}; ``box`` is the YOLO box, or None if detection was skipped
    or found nothing.
    """
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    box = None
    if detector is not None:
        resized = img.resize((IMG_W, IMG_H))
        box = detect(detector, resized, device)

    if box is not None:
        box[0] = max(0, box[0] - BOX_PAD_X)
        box[1] = max(0, box[1] - BOX_PAD_Y)
        box[2] = min(IMG_W, box[2] + BOX_PAD_X)
        box[3] = min(IMG_H, box[3] + BOX_PAD_Y)
        crop = resized.crop(tuple(int(v) for v in box))
        canvas = np.zeros((IMG_H, IMG_W, 3))
        canvas[box[1]:box[1] + crop.size[1], box[0]:box[0] + crop.size[0]] = crop
        x = transforms.ToTensor()(canvas.astype(np.uint8))
    else:
        x = transforms.Compose([transforms.ToTensor(), transforms.Resize((IMG_H, IMG_W))])(img)

    out = segmenter([x.to(device).float()])[0]
    if len(out["scores"]) == 0:
        raise RuntimeError(f"Mask R-CNN found no fish in {path}")
    best = torch.argmax(out["scores"])
    keep = (out["masks"][best].cpu() > 0.5).expand(3, IMG_H, IMG_W) * 1

    gray = TF.rgb_to_grayscale(x * keep)
    binary = torch.where(gray > 0, torch.tensor(1.0), torch.tensor(0.0))
    binary = np.transpose(np.array(binary), (1, 2, 0))
    return close_mask(binary), box
