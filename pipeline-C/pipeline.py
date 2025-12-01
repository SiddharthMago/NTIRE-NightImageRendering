import os
import json
from glob import glob

import numpy as np
import imageio.v2 as imageio
import cv2
import pandas as pd
from tqdm import tqdm
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def load_meta(meta_path: str):
    with open(meta_path, "r") as f:
        meta = json.load(f)
    return meta


def demosaic_from_cfa(raw_norm: np.ndarray, cfa_pattern):
    """
    Simple Bayer demosaic using OpenCV, trying to respect the CFA pattern.
    cfa_pattern is like [0,1,1,2] meaning:
        [R G;
         G B]  (0=R, 1=G, 2=B)

    If pattern is unknown, we fall back to RGGB.
    """
    pattern = tuple(cfa_pattern)
    cvt_code = cv2.COLOR_BayerRG2RGB

    if pattern == (0, 1, 1, 2):
        cvt_code = cv2.COLOR_BayerRG2RGB
    # You can extend this if other patterns appear.

    raw_16 = np.clip(raw_norm * 65535.0, 0, 65535).astype(np.uint16)
    rgb = cv2.cvtColor(raw_16, cvt_code).astype(np.float32) / 65535.0
    return rgb


def apply_white_balance(rgb: np.ndarray, as_shot_neutral):
    """
    as_shot_neutral ~ [r_inv, g_inv, b_inv]; convert to gains and normalize by green.
    """
    wb = np.array(as_shot_neutral, dtype=np.float32)  # inverse gains
    gains = 1.0 / (wb + 1e-8)
    gains = gains / gains[1]  # normalize by green
    rgb_wb = rgb * gains[None, None, :]
    return np.clip(rgb_wb, 0.0, 1.0)


def denoise_and_enhance(rgb: np.ndarray):
    """
    Classical denoise + local contrast + gamma.
    Stronger than Method A, but still pure image processing.
    """
    # Convert to uint8
    rgb_8 = np.clip(rgb * 255.0, 0, 255).astype(np.uint8)

    # Mild colored denoising
    denoised = cv2.fastNlMeansDenoisingColored(
        rgb_8, None,
        h=7, hColor=7,
        templateWindowSize=7,
        searchWindowSize=21,
    )

    # CLAHE on L channel
    lab = cv2.cvtColor(denoised, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_clahe = clahe.apply(l)
    lab_clahe = cv2.merge([l_clahe, a, b])
    rgb_clahe = cv2.cvtColor(lab_clahe, cv2.COLOR_LAB2RGB)

    out = rgb_clahe.astype(np.float32) / 255.0
    gamma = 1.0 / 2.2
    out = np.power(np.clip(out, 0.0, 1.0), gamma)
    return np.clip(out, 0.0, 1.0)


def process_one_image(raw_dir, gt_dir, stem):
    """
    Full Method C pipeline for a single image stem like '0', '100', etc.
    Returns (pred, gt) in [0,1] or (None, None) if something missing.
    """
    raw_png = os.path.join(raw_dir, f"{stem}.png")
    meta_json = os.path.join(raw_dir, f"{stem}.json")

    if not os.path.isfile(raw_png) or not os.path.isfile(meta_json):
        print(f"[WARN] RAW or JSON missing for {stem}, skipping.")
        return None, None

    # GT: try .JPG then .jpg
    gt_jpg = os.path.join(gt_dir, f"{stem}.JPG")
    if not os.path.isfile(gt_jpg):
        gt_jpg = os.path.join(gt_dir, f"{stem}.jpg")
        if not os.path.isfile(gt_jpg):
            print(f"[WARN] GT not found for {stem}, skipping.")
            return None, None

    # 1) Load RAW + metadata
    raw = imageio.imread(raw_png).astype(np.float32)
    meta = load_meta(meta_json)

    black_level = np.array(meta["black_level"], dtype=np.float32)
    white_level = float(meta["white_level"])
    cfa_pattern = meta["cfa_pattern"]
    as_shot_neutral = meta["as_shot_neutral"]
    huawei_bounds = meta["huawei_bounds"]  # [y0, y1, x0, x1]

    # 2) Normalize RAW
    black_scalar = float(black_level[0])
    raw_norm = (raw - black_scalar) / (white_level - black_scalar + 1e-8)
    raw_norm = np.clip(raw_norm, 0.0, 1.0)

    # 3) Demosaic
    rgb = demosaic_from_cfa(raw_norm, cfa_pattern)

    # 4) Crop to bounds
    y0, y1, x0, x1 = huawei_bounds
    h, w, _ = rgb.shape
    y0 = max(0, min(h - 1, y0))
    y1 = max(0, min(h, y1))
    x0 = max(0, min(w - 1, x0))
    x1 = max(0, min(w, x1))
    rgb = rgb[y0:y1, x0:x1, :]

    # 5) WB + classical ISP tweaks
    rgb = apply_white_balance(rgb, as_shot_neutral)
    rgb = denoise_and_enhance(rgb)

    # 6) Load GT and align shapes
    gt = imageio.imread(gt_jpg).astype(np.float32) / 255.0
    if gt.ndim == 2:
        gt = np.stack([gt] * 3, axis=-1)

    if rgb.shape[:2] != gt.shape[:2]:
        rgb = cv2.resize(
            rgb,
            (gt.shape[1], gt.shape[0]),
            interpolation=cv2.INTER_CUBIC,
        )

    rgb = np.clip(rgb, 0.0, 1.0)
    gt = np.clip(gt, 0.0, 1.0)
    return rgb, gt


def compute_metrics(pred: np.ndarray, gt: np.ndarray):
    psnr = peak_signal_noise_ratio(gt, pred, data_range=1.0)
    ssim = structural_similarity(gt, pred, multichannel=True, data_range=1.0)
    return float(psnr), float(ssim)


def main(
    raw_dir="data/raw",
    gt_dir="data/sony",
    out_dir="outputs_method_C",
    csv_path="metrics_method_C.csv",
    num_images=None,
):
    """
    Method C full run:
      - Iterate over data/raw/*.png
      - Use file stem as image ID (matching Method A/B scheme).
      - Save metrics as image,psnr,ssim
    """
    ensure_dir(out_dir)

    raw_pngs = glob(os.path.join(raw_dir, "*.png"))

    if not raw_pngs:
        print(f"No RAW PNGs found in {raw_dir}")
        return

    # Sort by numeric stem so 0,1,2,...,10 not 0,1,10,100,...
    def stem_key(p):
        s = os.path.splitext(os.path.basename(p))[0]
        try:
            return int(s)
        except ValueError:
            return s  # fallback: lexicographic

    raw_pngs = sorted(raw_pngs, key=stem_key)

    if num_images is not None:
        raw_pngs = raw_pngs[:num_images]

    records = []

    for raw_path in tqdm(raw_pngs, desc="Method C (classical ISP)"):
        stem = os.path.splitext(os.path.basename(raw_path))[0]  # e.g., "0", "100", ...
        pred, gt = process_one_image(raw_dir, gt_dir, stem)
        if pred is None or gt is None:
            continue

        # Save output for inspection
        out_path = os.path.join(out_dir, f"{stem}.png")
        imageio.imwrite(
            out_path,
            np.clip(pred * 255.0, 0, 255).astype(np.uint8),
        )

        psnr, ssim = compute_metrics(pred, gt)
        records.append(
            {
                "image": int(stem) if stem.isdigit() else stem,
                "psnr": psnr,
                "ssim": ssim,
            }
        )

    if not records:
        print("No images processed – check your paths / GT files.")
        return

    df = pd.DataFrame(records)
    df.to_csv(csv_path, index=False)

    print(f"[DONE] Processed {len(df)} images.")
    print(f"[INFO] Metrics saved to: {csv_path}")
    print(f"Mean PSNR: {df['psnr'].mean():.4f} dB")
    print(f"Mean SSIM: {df['ssim'].mean():.4f}")


if __name__ == "__main__":
    base_path = "pipeline-C"
    main(
        raw_dir="data/raw",
        gt_dir="data/sony",
        out_dir=base_path + "/C_output",
        csv_path=base_path + "/C-metrics.csv",
        num_images=None,  # set to e.g. 50 for a quick sanity test
    )