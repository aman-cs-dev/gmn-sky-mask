"""Loading + analysis primitives for the sky-mask checker (see check_masks.py)."""
import os
import struct

import cv2
import numpy as np
from PIL import Image

cv2.setNumThreads(1)

FLAT_NAME = "flat.bmp"
MASK_NAMES = ("mask.bmp", "masked.bmp")  # data on disk uses mask.bmp; accept both
MIN_STRONG_GRAD = 24.0  # Sobel magnitude after blur; tuned so quantisation rings are ignored but trees/hills pass
MIN_WEAK_GRAD = 12.0
ANALYSIS_W = 640  # all edge analysis is done at this width so thresholds are size-independent


class MaskError(Exception):
    """Raised when a file cannot be turned into an image. .code is a short machine tag."""

    def __init__(self, code, msg):
        super().__init__(msg)
        self.code = code


# --------------------------------------------------------------------------- loading
def _parse_bmp_fallback(path):
    """Minimal BMP reader for files PIL rejects (e.g. 8-bit data with a bogus BITFIELDS header)."""
    with open(path, "rb") as fh:
        data = fh.read()
    off = struct.unpack_from("<I", data, 10)[0]
    hsize = struct.unpack_from("<I", data, 14)[0]
    w, h = struct.unpack_from("<ii", data, 18)
    bpp = struct.unpack_from("<H", data, 28)[0]
    ncol = struct.unpack_from("<I", data, 46)[0] if hsize >= 40 else 0
    top_down = h < 0
    h = abs(h)
    stride = ((w * bpp + 31) // 32) * 4
    if off + stride * h > len(data):
        raise MaskError("TRUNCATED_BMP", "BMP pixel data is truncated")
    rows = np.frombuffer(data, np.uint8, count=stride * h, offset=off).reshape(h, stride)
    if bpp == 8:
        ncol = ncol or 256
        pal = np.frombuffer(data, np.uint8, count=ncol * 4, offset=14 + hsize).reshape(-1, 4)
        gray_pal = (0.114 * pal[:, 0] + 0.587 * pal[:, 1] + 0.299 * pal[:, 2]).round().astype(np.uint8)
        idx = rows[:, :w]
        out = gray_pal[np.minimum(idx, len(gray_pal) - 1)]
    elif bpp in (24, 32):
        px = rows[:, : w * bpp // 8].reshape(h, w, bpp // 8)
        out = (0.114 * px[..., 0] + 0.587 * px[..., 1] + 0.299 * px[..., 2]).round().astype(np.uint8)
    else:
        raise MaskError("UNSUPPORTED_BMP", f"unsupported BMP depth {bpp}")
    return out if top_down else out[::-1].copy()


def read_gray(path):
    """Read any BMP as uint8 grayscale. Raises MaskError with a specific code on failure."""
    if not os.path.exists(path):
        raise MaskError("MISSING_FILE", "file not found")
    size = os.path.getsize(path)
    if size == 0:
        raise MaskError("EMPTY_FILE", "file is 0 bytes")
    with open(path, "rb") as fh:
        magic = fh.read(4)
    try:  # content-based: some "*.bmp" files are really JPEGs, so don't trust the extension
        im = Image.open(path)
        im.load()
    except Exception:
        if magic[:2] != b"BM":
            raise MaskError("NOT_AN_IMAGE", f"not an image (starts with {magic!r}) - file is not a BMP")
        try:
            return _parse_bmp_fallback(path)
        except MaskError:
            raise
        except Exception as e:  # noqa: BLE001
            raise MaskError("UNREADABLE", f"cannot decode BMP: {e}")
    if im.mode == "RGBA":  # drop alpha; masks here encode the mask in the colour channels
        im = im.convert("RGB")
    return np.array(im.convert("L"))


def image_format(path):
    """Real container format by content ('BMP', 'JPEG', ...), or None if PIL cannot identify it."""
    try:
        with Image.open(path) as im:
            return im.format
    except Exception:
        return None


def find_mask_path(folder):
    for n in MASK_NAMES:
        p = os.path.join(folder, n)
        if os.path.exists(p):
            return p
    return os.path.join(folder, MASK_NAMES[0])


# --------------------------------------------------------------------------- analysis
def _small(g, width=ANALYSIS_W):
    h, w = g.shape
    if w == width:
        return g
    return cv2.resize(g, (width, max(1, round(h * width / w))), interpolation=cv2.INTER_AREA)


def edge_map(flat):
    """Strong, long edge structure in the flat image at analysis resolution.

    Returns (edges_bool, small_flat). Stars/hot pixels are removed by a median filter; noise-relative
    thresholds adapt to each camera; short fragments (noise, residual stars) are dropped.
    """
    g = _small(flat)
    g = cv2.medianBlur(g, 5)
    gf = cv2.GaussianBlur(g.astype(np.float32), (0, 0), 1.5)
    gx = cv2.Sobel(gf, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gf, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.hypot(gx, gy)
    noise = float(np.percentile(grad, 30)) + 1e-3
    # Noise-relative thresholds alone are fooled by clean, 8-bit-quantised skies (posterisation rings
    # look like edges when the noise floor is ~0), so also require a minimum absolute contrast.
    strong = grad > max(12 * noise, MIN_STRONG_GRAD)
    weak = grad > max(5 * noise, MIN_WEAK_GRAD)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(weak.astype(np.uint8), connectivity=8)
    has_strong = np.zeros(n, bool)
    has_strong[np.unique(lab[strong])] = True
    ext = np.maximum(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT])
    keep = has_strong & (ext >= 25) & (stats[:, cv2.CC_STAT_AREA] >= 40)
    keep[0] = False
    return keep[lab], g


def clean_binary(sky, min_speck, min_hole):
    """sky: bool (True = sky/keep). Remove tiny masked specks and fill tiny sky holes.

    Returns (clean_sky, n_specks_removed, n_holes_filled).
    """
    sky = sky.copy()
    masked = (~sky).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(masked, connectivity=8)
    specks = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] < min_speck]
    for i in specks:
        sky[lab == i] = True
    n2, lab2, stats2, _ = cv2.connectedComponentsWithStats(sky.astype(np.uint8), connectivity=4)
    holes = [i for i in range(1, n2) if stats2[i, cv2.CC_STAT_AREA] < min_hole]
    for i in holes:
        sky[lab2 == i] = False
    return sky, len(specks), len(holes)


def refine_grabcut(flat, sky, band=8, iters=4):
    """Snap the mask boundary to the image using GrabCut restricted to +/-`band` px around it.

    sky: bool, True = sky. Returns a new bool array. Pixels farther than `band` from the boundary are
    held fixed, so this can only move the boundary a few pixels - it cannot invent or delete objects.
    """
    h, w = flat.shape
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * band + 1,) * 2)
    u = sky.astype(np.uint8)
    sure_sky = cv2.erode(u, k) > 0
    sure_obj = cv2.erode(1 - u, k) > 0
    if sure_sky.sum() < 500 or sure_obj.sum() < 500:
        return sky
    g = cv2.medianBlur(flat, 3)
    gb = cv2.GaussianBlur(g, (0, 0), 2.5)
    loc = cv2.GaussianBlur(np.abs(g.astype(np.float32) - gb), (0, 0), 2.0)
    img = cv2.merge([g, gb, np.clip(loc * 20, 0, 255).astype(np.uint8)])
    gc = np.where(u > 0, cv2.GC_PR_BGD, cv2.GC_PR_FGD).astype(np.uint8)  # FGD = object (masked)
    gc[sure_sky] = cv2.GC_BGD
    gc[sure_obj] = cv2.GC_FGD
    bg = np.zeros((1, 65), np.float64)
    fg = np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(img, gc, None, bg, fg, iters, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return sky
    return ~((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD))


def resize_sky(sky, size_wh):
    """Resize a bool mask to (w, h) with smooth interpolation then re-threshold."""
    f = cv2.resize(sky.astype(np.float32), size_wh, interpolation=cv2.INTER_LINEAR)
    return f >= 0.5


def derive_from_photo_mask(g):
    """Some 'masks' are really a photo with one region painted a constant colour.

    Two layouts occur in this data:
      * sky is pure white and the masked regions show photo content / dark gray  -> sky = white pixels
      * the photo is the sky and the masked regions are painted solid 255 or 0/1 -> masked = painted value
    Returns (sky_bool or None, note). Only trusted if a single extreme value covers a plausible area.
    """
    white = float((g >= 250).mean())
    if white >= 0.60:
        return g >= 250, f"sky = pure white pixels ({white:.0%}); everything else treated as masked"
    for v, sel in ((255, g >= 250), (0, g <= 1)):
        frac = float(sel.mean())
        if 0.02 <= frac < 0.60:
            return ~sel, f"masked = painted value {v} ({frac:.0%} of pixels); rest is photo"
    return None, "mask is a photo with no recognisable painted region"
