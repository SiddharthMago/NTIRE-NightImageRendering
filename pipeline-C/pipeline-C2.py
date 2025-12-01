import os
import json
import csv
import numpy as np

import imageio.v2 as imageio
import cv2
from tqdm import tqdm

from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def load_raw_and_meta(raw_dir, idx):
    """Load RAW Bayer PNG and its JSON metadata."""
    raw_path = os.path.join(raw_dir, f"{idx}.png")
    json_path = os.path.join(raw_dir, f"{idx}.json")

    if not os.path.exists(raw_path) or not os.path.exists(json_path):
        return None, None

    raw = imageio.imread(raw_path)  # uint16 Bayer
    with open(json_path, "r") as f:
        meta = json.load(f)

    return raw, meta


def linearize_raw(raw, meta):
    """Apply black/white level normalization to [0,1]."""
    black_level = meta.get("black_level", [0, 0, 0, 0])
    white_level = meta.get("white_level", 4095)

    # Use average black level across channels for simplicity
    black = float(np.mean(black_level))
    white = float(white_level)

    raw = raw.astype(np.float32)
    raw_lin = (raw - black) / max(white - black, 1.0)
    raw_lin = np.clip(raw_lin, 0.0, 1.0)
    return raw_lin


def get_bayer_code(meta):
    """
    Map cfa_pattern to an OpenCV Bayer conversion code.
    cfa_pattern is e.g. [0,1,1,2] where 0=R, 1=G, 2=B.
    We map it to one of: RGGB, GRBG, GBRG, BGGR.
    """
    cfa = meta.get("cfa_pattern", [0, 1, 1, 2])
    cfa_tuple = tuple(cfa)

    # 0=R, 1=G, 2=B
    # [0,1,1,2] => RGGB
    # [1,0,2,1] => GRBG
    # [1,2,0,1] => GBRG
    # [2,1,1,0] => BGGR
    mapping = {
        (0, 1, 1, 2): cv2.COLOR_BayerRG2BGR,
        (1, 0, 2, 1): cv2.COLOR_BayerGR2BGR,
        (1, 2, 0, 1): cv2.COLOR_BayerGB2BGR,
        (2, 1, 1, 0): cv2.COLOR_BayerBG2BGR,
    }

    return mapping.get(cfa_tuple, cv2.COLOR_BayerRG2BGR)


def demosaic_and_wb(raw_lin, meta):
    """Demosaic Bayer to BGR and apply white balance using as_shot_neutral."""
    # Convert to 8-bit for OpenCV demosaicing
    raw_8 = np.clip(raw_lin * 255.0, 0, 255).astype(np.uint8)

    bayer_code = get_bayer_code(meta)
    bgr = cv2.cvtColor(raw_8, bayer_code)

    # White balance: as_shot_neutral gives something like [R_inv, G_inv, B_inv]
    as_shot_neutral = meta.get("as_shot_neutral", [1.0, 1.0, 1.0])
    as_shot_neutral = np.array(as_shot_neutral, dtype=np.float32)

    # Gains are inverse of as_shot_neutral, normalized to mean 1
    gains = 1.0 / (as_shot_neutral + 1e-8)
    gains = gains / np.mean(gains)

    # bgr is H x W x 3 in B,G,R order
    bgr_f = bgr.astype(np.float32) / 255.0
    # Apply gains in RGB order first
    rgb_f = bgr_f[..., ::-1]  # BGR -> RGB
    for c in range(3):
        rgb_f[..., c] *= gains[c]

    rgb_f = np.clip(rgb_f, 0.0, 1.0)
    # Back to BGR float
    bgr_f = rgb_f[..., ::-1]
    return bgr_f


def enhance_and_denoise(bgr_f):
    """
    Classical enhancement:
    - light denoising (fastNlMeans)
    - CLAHE on L-channel
    - gamma correction
    """
    # To uint8 for OpenCV denoising + CLAHE
    bgr_8 = np.clip(bgr_f * 255.0, 0, 255).astype(np.uint8)

    # 1) Non-local means denoising (light)
    # These parameters are deliberately modest so we don't over-smooth.
    bgr_8 = cv2.fastNlMeansDenoisingColored(
        bgr_8, None,
        h=5, hColor=5,
        templateWindowSize=7,
        searchWindowSize=21
    )

    # 2) CLAHE on L channel in LAB
    lab = cv2.cvtColor(bgr_8, cv2.COLOR_BGR2LAB)
    L, A, B = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    L_clahe = clahe.apply(L)
    lab_clahe = cv2.merge([L_clahe, A, B])
    bgr_8 = cv2.cvtColor(lab_clahe, cv2.COLOR_LAB2BGR)

    # 3) Gamma correction (to sRGB-ish)
    bgr_f = bgr_8.astype(np.float32) / 255.0
    gamma = 1.0 / 2.2
    bgr_f = np.power(np.clip(bgr_f, 0.0, 1.0), gamma)

    return bgr_f


def compute_metrics(gt_rgb, out_rgb):
    """Compute PSNR/SSIM in [0,1] float space."""
    gt = gt_rgb.astype(np.float32) / 255.0
    out = out_rgb.astype(np.float32) / 255.0

    # Ensure same shape
    if gt.shape != out.shape:
        out = cv2.resize(out, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_CUBIC)

    psnr = peak_signal_noise_ratio(gt, out, data_range=1.0)
    try:
        ssim = structural_similarity(gt, out, channel_axis=-1)
    except TypeError:
        # For older skimage versions
        ssim = structural_similarity(gt, out, multichannel=True)

    return psnr, ssim


def main(
    raw_dir="data/raw",
    gt_dir="data/sony",
    out_dir="outputs_method_C",
    csv_path="metrics_method_C.csv",
    num_images=1000,
):
    os.makedirs(out_dir, exist_ok=True)

    results = []

    for idx in tqdm(range(num_images), desc="Method C (classical ISP)"):
        raw, meta = load_raw_and_meta(raw_dir, idx)
        if raw is None:
            print(f"[WARN] RAW or JSON missing for {idx}, skipping.")
            continue

        gt_path_jpg = os.path.join(gt_dir, f"{idx}.JPG")
        gt_path_jpeg = os.path.join(gt_dir, f"{idx}.jpeg")
        if os.path.exists(gt_path_jpg):
            gt_path = gt_path_jpg
        elif os.path.exists(gt_path_jpeg):
            gt_path = gt_path_jpeg
        else:
            print(f"[WARN] GT not found for {idx}, skipping.")
            continue

        gt_rgb = imageio.imread(gt_path)  # should be RGB already

        # ----- Classical pipeline -----
        raw_lin = linearize_raw(raw, meta)
        bgr_lin = demosaic_and_wb(raw_lin, meta)
        bgr_enhanced = enhance_and_denoise(bgr_lin)

        out_rgb = (np.clip(bgr_enhanced, 0.0, 1.0) * 255.0).astype(np.uint8)
        out_rgb = out_rgb[..., ::-1]  # BGR -> RGB for saving

        out_path = os.path.join(out_dir, f"{idx}.png")
        imageio.imwrite(out_path, out_rgb)

        # ----- Metrics -----
        psnr, ssim = compute_metrics(gt_rgb, out_rgb)
        results.append((idx, psnr, ssim))

    if not results:
        print("No images processed – check your paths.")
        return

    # Save CSV
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "psnr", "ssim"])
        for idx, psnr, ssim in results:
            writer.writerow([idx, psnr, ssim])

    # Print summary
    psnrs = np.array([r[1] for r in results], dtype=np.float32)
    ssims = np.array([r[2] for r in results], dtype=np.float32)

    print(f"\n===== Method C Metrics ({csv_path}) =====")
    print(f"Images processed: {len(results)}")
    print(f"Mean PSNR : {psnrs.mean():.4f} dB")
    print(f"Std  PSNR : {psnrs.std():.4f} dB")
    print(f"Mean SSIM : {ssims.mean():.4f}")
    print(f"Std  SSIM : {ssims.std():.4f}")


if __name__ == "__main__":
    base_path = "pipeline-C"
    main(
        raw_dir="data/raw",
        gt_dir="data/sony",
        out_dir=base_path + "/C2_output",
        csv_path=base_path + "/C2-metrics.csv",
        num_images=None,
    )