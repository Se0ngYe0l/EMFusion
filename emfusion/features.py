"""The 11 morphological (non-image) features of Table 2, computed from a binary mask.

The mask is a 2-D array (H x W) with fish pixels = 255 and background = 0, as
produced by :func:`emfusion.pipeline.segment`.

Feature order (and the CSV column names used throughout the code):

    ===  ===========  =====================================================
    No.  CSV column   Paper name
    ===  ===========  =====================================================
    1    width        Length (bounding-box x extent)
    2    height       Height (bounding-box y extent)
    3    pixel        Total area (number of fish pixels)
    4    slope1       Slope1
    5    slope2       Slope2
    6    slope3       Slope3
    7    slope4       Slope4
    8    hdw          Height to length ratio
    9    wdh          Length to height ratio
    10   curvation    Curvature1
    11   curvation2   Curvature2
    ===  ===========  =====================================================
"""
import numpy as np
from skimage.measure import find_contours, label, regionprops

# Column order of extract_features()' output.
FEATURE_NAMES = ["width", "height", "pixel", "wdh", "hdw",
                 "slope1", "slope2", "curvation", "slope3", "slope4", "curvation2"]

# Feature subsets of Table 5. Order matters: it is the input order of the
# non-image encoder, so it must match the checkpoint being loaded.
FEATURE_SETS = {
    5: ["height", "width", "pixel", "wdh", "hdw"],
    8: ["height", "width", "pixel", "wdh", "hdw", "slope1", "slope2", "curvation"],
    11: ["height", "width", "pixel", "wdh", "hdw",
         "slope1", "slope2", "curvation", "slope3", "slope4", "curvation2"],
}


def mask_bbox(mask):
    """[x1, y1, x2, y2] of the first connected contour region of ``mask``."""
    h, w = mask.shape
    border = np.zeros((h, w))
    for contour in find_contours(mask, 128):
        for r, c in contour:
            border[int(r)][int(c)] = 255
    props = regionprops(label(border))
    if not props:
        return [0, 0, 900, 1200]
    y1, x1, y2, x2 = props[0].bbox
    return [x1, y1, x2, y2]


def _top_edge_points(region):
    """(x, y) of the top-most fish pixel in every column of ``region``.

    Points are returned in row-major order.
    """
    white = region == 255
    has = white.any(axis=0)
    xs = np.nonzero(has)[0]
    ys = white[:, has].argmax(axis=0)
    order = np.lexsort((xs, ys))  # sort by row, then column
    return xs[order], ys[order]


def _quad_coeff(region):
    x, y = _top_edge_points(region)
    return np.poly1d(np.polyfit(x, y, 2))[2]


def extract_features(mask, whole_body_curvature2=False):
    """Return the 11 features as a list, in :data:`FEATURE_NAMES` order."""
    img = np.asarray(mask)
    bx1, by1, bx2, by2 = mask_bbox(img)

    width = bx2 - bx1
    height = by2 - by1
    pixel = int(np.count_nonzero(img == 255))

    # Key points: top of the body (≈ gill cover), right end, left end.
    x1, y1 = np.median(np.where(img[by1 + 1] == 255)[0]), by1
    x2, y2 = bx2, np.median(np.where(img[:, bx2 - 1] == 255)[0])
    x4, y4 = bx1, np.median(np.where(img[:, bx1 + 1] == 255)[0])

    slope1 = np.abs((y2 - y1) / (x2 - x1))
    slope2 = np.abs((y4 - y1) / (x4 - x1))
    slope3 = np.abs((y1 - by2) / (x2 - x1))
    slope4 = np.abs((by2 - y1) / (bx1 - x1))
    # The head can be on either side; the steeper slope is always slope1 / slope3.
    if slope1 < slope2:
        slope1, slope2 = slope2, slope1
    if slope3 < slope4:
        slope3, slope4 = slope4, slope3

    head_left = -(x1 - x2) > x1 - x4
    rows = slice(y1, int(y4 + 1))

    # Curvature1: quadratic fit of the upper contour over twice the head length.
    if head_left:
        w = int(x1 - x4)
        region = img[rows, x4:x4 + 2 * w]
    else:
        w = int(x2 - x1)
        region = img[rows, x2 - 2 * w:x2]
    curvation = _quad_coeff(region)

    # Curvature2
    if not whole_body_curvature2:
        curvation2 = curvation
    else:
        region2 = img[rows, x4:] if head_left else img[rows, :x2]
        curvation2 = _quad_coeff(region2)

    return [width, height, pixel, width / height, height / width,
            slope1, slope2, curvation, slope3, slope4, curvation2]
