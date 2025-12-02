import numpy as np
import cv2
import json
from PIL import Image

# -------------------------
# Baseline-B cropping logic
# -------------------------

def crop_by_bounds(image: np.ndarray, bounds_coords: tuple) -> np.ndarray:
    h_start, h_end, w_start, w_end = bounds_coords
    return image[h_start:h_end, w_start:w_end]


def upper_crop(img, upper_bound=200):
    mid = img.shape[1] // 2
    return img[upper_bound:upper_bound + 2000, mid - 1000:mid + 1000]


def crop_resize(undistorted_img: np.ndarray, bounds: tuple[int, int, int, int]):
    """
    Crops and resizes image to 2000x2000 using the same logic
    as baseline-B.

    Steps:
      - resize to (2654, 3538)
      - crop by Huawei bounds
      - upper 2000x2000 crop centered horizontally
    """
    resized = cv2.resize(undistorted_img, dsize=(2654, 3538))
    cropped = crop_by_bounds(resized, bounds)
    cropped = upper_crop(cropped)
    return cropped

# -------------------------
# RAW → phone-like rendering
# -------------------------

def bayer_pattern_from_list(cfa_pattern):
    if isinstance(cfa_pattern, list):
        mapping = {0: "R", 1: "G", 2: "B"}
        try:
            return "".join(mapping[int(v)] for v in cfa_pattern)
        except Exception:
            return "RGGB"
    elif isinstance(cfa_pattern, str):
        return cfa_pattern
    else:
        return "RGGB"


def apply_white_balance(rgb, as_shot_neutral):
    if as_shot_neutral is None or len(as_shot_neutral) != 3:
        return rgb

    as_shot_neutral = np.array(as_shot_neutral, dtype=np.float32)
    as_shot_neutral = as_shot_neutral / as_shot_neutral[1]
    gains = 1.0 / as_shot_neutral  # [gain_r, gain_g, gain_b]

    rgb_wb = rgb.astype(np.float32)
    rgb_wb[..., 0] *= gains[0]
    rgb_wb[..., 1] *= gains[1]
    rgb_wb[..., 2] *= gains[2]

    return np.clip(rgb_wb, 0.0, 1.0)


def tone_map_simple(rgb_lin, gamma=2.2, contrast=1.1):
    rgb = np.clip(rgb_lin, 0.0, 1.0)
    rgb = np.power(rgb, 1.0 / gamma)
    rgb = (rgb - 0.5) * contrast + 0.5
    return np.clip(rgb, 0.0, 1.0)


def render_phone_like(raw_png_path, raw_json_path, out_path):
    """
    Approximate phone-like rendering from NTIRE RAW, using the same
    crop_resize() logic as baseline-B so that crops align with ISP/Hybrid.

    Steps:
      - load RAW Bayer PNG
      - black/white normalization
      - demosaic using CFA pattern
      - flip vertically (NTIRE convention)
      - metadata-based white balance
      - simple tone mapping
      - orientation correction
      - crop + resize via baseline-B's crop_resize (2000x2000)
    """

    # ------------------------------
    # Load RAW image (Bayer mosaic)
    # ------------------------------
    raw = cv2.imread(raw_png_path, cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise ValueError(f"RAW image not found at: {raw_png_path}")
    raw = raw.astype(np.float32)

    # ------------------------------
    # Load metadata
    # ------------------------------
    with open(raw_json_path, "r") as f:
        meta = json.load(f)

    black = np.array(meta.get("black_level", 0), dtype=np.float32)
    white = np.array(meta.get("white_level", 4095), dtype=np.float32)

    black_scalar = float(black.mean()) if black.ndim > 0 else float(black)
    white_scalar = float(white.mean()) if white.ndim > 0 else float(white)

    if white_scalar <= black_scalar:
        white_scalar = black_scalar + 1.0

    # ------------------------------
    # Normalize RAW (no crop yet)
    # ------------------------------
    raw_norm = (raw - black_scalar) / (white_scalar - black_scalar)
    raw_norm = np.clip(raw_norm, 0.0, 1.0)

    # ------------------------------
    # Demosaic to RGB
    # ------------------------------
    raw_u8 = (raw_norm * 255).astype(np.uint8)

    pattern = bayer_pattern_from_list(meta.get("cfa_pattern", [0, 1, 1, 2]))
    demosaic_codes = {
        "RGGB": cv2.COLOR_BayerRG2RGB,
        "BGGR": cv2.COLOR_BayerBG2RGB,
        "GRBG": cv2.COLOR_BayerGR2RGB,
        "GBRG": cv2.COLOR_BayerGB2RGB,
    }
    cvt = demosaic_codes.get(pattern, cv2.COLOR_BayerRG2RGB)
    rgb = cv2.cvtColor(raw_u8, cvt).astype(np.float32) / 255.0  # [0,1]

    # NTIRE convention: vertical flip to roughly match GT framing
    rgb = cv2.flip(rgb, 0)

    # ------------------------------
    # White balance + tone mapping
    # ------------------------------
    as_shot_neutral = meta.get("as_shot_neutral", None)
    rgb_wb = apply_white_balance(rgb, as_shot_neutral)

    rgb_tone = tone_map_simple(rgb_wb, gamma=2.2, contrast=1.1)

    # ------------------------------
    # Orientation correction
    # ------------------------------
    orientation = meta.get("orientation", "Horizontal (normal)")
    if orientation == "Rotate 90 CW":
        rgb_tone = cv2.rotate(rgb_tone, cv2.ROTATE_90_CLOCKWISE)
    elif orientation == "Rotate 90 CCW":
        rgb_tone = cv2.rotate(rgb_tone, cv2.ROTATE_90_COUNTERCLOCKWISE)
    elif orientation == "Rotate 180":
        rgb_tone = cv2.rotate(rgb_tone, cv2.ROTATE_180)

    # ------------------------------
    # Baseline-B style crop + resize
    # ------------------------------
    bounds = meta.get("huawei_bounds", [0, rgb_tone.shape[0], 0, rgb_tone.shape[1]])
    bounds_tuple = tuple(int(x) for x in bounds)

    rgb_cropped = crop_resize(rgb_tone, bounds_tuple)

    # ------------------------------
    # Save as 8-bit JPEG
    # ------------------------------
    rgb_8bit = (np.clip(rgb_cropped, 0.0, 1.0) * 255.0).astype(np.uint8)
    Image.fromarray(rgb_8bit).save(out_path, quality=95)
    print(f"Saved phone-like rendering to: {out_path}")


if __name__ == "__main__":
    render_phone_like(
        raw_png_path="data/raw/11.png",
        raw_json_path="data/raw/11.json",
        out_path="phone_like_11.jpg"
    )

    render_phone_like(
        raw_png_path="data/raw/116.png",
        raw_json_path="data/raw/116.json",
        out_path="phone_like_116.jpg"
    )