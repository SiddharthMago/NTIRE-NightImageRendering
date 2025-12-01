import os
import glob
import json

import numpy as np
from tqdm import tqdm
from imageio import imread, imwrite
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from skimage.color import rgb2gray
from skimage.transform import resize

# ---- Paths ----
RAW_DIR = "data/raw"       # Huawei RAW PNG + JSON
GT_DIR = "data/sony"       # Sony JPEG GT (0.JPG, 1.JPG, ...)
OUT_DIR = "baseline-A/output"
CSV_PATH = "baseline-A/baseline_metrics.csv"

os.makedirs(OUT_DIR, exist_ok=True)


def find_gt_path(stem: str) -> str:
    """
    Try to find a GT image for a given stem, being robust to extension / case.
    e.g., stem='0' → 0.JPG, 0.jpg, 0.png, ...
    """
    exts = [".JPG", ".jpg", ".JPEG", ".jpeg", ".png", ".PNG"]
    for ext in exts:
        candidate = os.path.join(GT_DIR, stem + ext)
        if os.path.exists(candidate):
            return candidate
    return None


def load_raw_and_meta(stem: str):
    """
    Load RAW PNG (16-bit) and its JSON metadata.
    Returns (raw_image_float, meta_dict) or (None, None) if missing.
    """
    raw_path = os.path.join(RAW_DIR, f"{stem}.png")
    json_path = os.path.join(RAW_DIR, f"{stem}.json")

    if not os.path.exists(raw_path):
        print(f"[WARN] RAW not found for {stem}, expected {raw_path}")
        return None, None
    if not os.path.exists(json_path):
        print(f"[WARN] JSON not found for {stem}, expected {json_path}")
        return None, None

    raw = imread(raw_path)  # likely uint16, shape (H, W)
    with open(json_path, "r") as f:
        meta = json.load(f)

    return raw, meta


def simple_raw_to_gray(raw: np.ndarray, meta: dict) -> np.ndarray:
    """
    Very simple non-ML RAW → grayscale image:
    - subtract black_level
    - divide by (white_level - black_level)
    - crop using huawei_bounds
    No demosaicing / WB / tone mapping – intentionally minimal for Method A.
    """

    # RAW is Bayer, single channel; we treat it as single-channel intensity
    raw = raw.astype(np.float32)

    # Black/white levels from metadata
    black_level = meta.get("black_level", [0, 0, 0, 0])
    white_level = meta.get("white_level", 4095)

    # For simplicity, use the average black level across channels
    if isinstance(black_level, list) and len(black_level) > 0:
        black = float(np.mean(black_level))
    else:
        black = float(black_level)

    white = float(white_level)

    # Normalize to [0, 1]
    denom = max(white - black, 1e-6)
    norm_raw = (raw - black) / denom
    norm_raw = np.clip(norm_raw, 0.0, 1.0)

    # Crop using huawei_bounds if present
    # huawei_bounds = [top, bottom, left, right]
    bounds = meta.get("huawei_bounds", None)
    if bounds is not None and len(bounds) == 4:
        top, bottom, left, right = bounds
        top = max(0, int(top))
        bottom = min(norm_raw.shape[0], int(bottom))
        left = max(0, int(left))
        right = min(norm_raw.shape[1], int(right))
        norm_raw = norm_raw[top:bottom, left:right]

    return norm_raw  # 2D float32 in [0, 1]


def load_gt_gray(gt_path: str, target_shape=None) -> np.ndarray:
    """
    Load GT image, convert to grayscale in [0, 1].
    Optionally resize to target_shape (H, W).
    """
    gt = imread(gt_path)

    # Convert to float [0,1]
    if gt.dtype == np.uint8:
        gt = gt.astype(np.float32) / 255.0
    elif gt.dtype == np.uint16:
        # If 16-bit GT ever appears
        gt = gt.astype(np.float32) / 65535.0
    else:
        gt = gt.astype(np.float32)
        gt = np.clip(gt, 0.0, 1.0)

    # Convert to grayscale if 3-channel
    if gt.ndim == 3:
        gt_gray = rgb2gray(gt)
    else:
        gt_gray = gt

    if target_shape is not None and gt_gray.shape != target_shape:
        gt_gray = resize(
            gt_gray,
            target_shape,
            order=1,
            mode="reflect",
            anti_aliasing=True,
            preserve_range=True,
        )

    return gt_gray.astype(np.float32)


def main():
    raw_pngs = sorted(glob.glob(os.path.join(RAW_DIR, "*.png")))
    if len(raw_pngs) == 0:
        print(f"[ERROR] No RAW PNGs found in {RAW_DIR}")
        return

    rows = []
    num_ok = 0

    for raw_path in tqdm(raw_pngs, desc="Method A (minimal RAW pipeline)"):
        stem = os.path.splitext(os.path.basename(raw_path))[0]  # e.g., "0", "100", ...

        # Load RAW & metadata
        raw, meta = load_raw_and_meta(stem)
        if raw is None:
            continue

        # Find GT
        gt_path = find_gt_path(stem)
        if gt_path is None:
            print(f"[WARN] GT not found for {stem}, skipping.")
            continue

        # Very simple RAW → grayscale image
        pred_gray = simple_raw_to_gray(raw, meta)

        # Load GT, grayscale, resize to pred_gray shape
        gt_gray = load_gt_gray(gt_path, target_shape=pred_gray.shape)

        # Compute metrics
        # Both arrays are 2D float [0,1]
        psnr_val = peak_signal_noise_ratio(gt_gray, pred_gray, data_range=1.0)
        ssim_val = structural_similarity(
            gt_gray, pred_gray, data_range=1.0, gaussian_weights=True
        )

        rows.append(f"{stem},{psnr_val},{ssim_val}")
        num_ok += 1

        # Save predicted grayscale image (for inspection)
        pred_u8 = (np.clip(pred_gray, 0.0, 1.0) * 255.0).round().astype(np.uint8)
        out_path = os.path.join(OUT_DIR, f"{stem}.png")
        imwrite(out_path, pred_u8)

    if num_ok == 0:
        print("No images processed – check your paths and filenames.")
        return

    # Write CSV: image,psnr,ssim
    with open(CSV_PATH, "w") as f:
        f.write("image,psnr,ssim\n")
        for line in rows:
            f.write(line + "\n")

    print(f"[DONE] Processed {num_ok} images.")
    print(f"[INFO] Metrics saved to: {CSV_PATH}")
    print(f"[INFO] Outputs saved to: {OUT_DIR}/")


if __name__ == "__main__":
    main()