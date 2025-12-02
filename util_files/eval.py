import cv2
import numpy as np
from pathlib import Path
from skimage.metrics import structural_similarity as ssim
import csv

# =========================
# PATHS (edit if needed)
# =========================
PRED_DIR = Path("/scratch/siddharth.mago/DIP_Project/baseline/output")
GT_DIR   = Path("/scratch/siddharth.mago/DIP_Project/data/sony")

SAVE_CSV = True
CSV_PATH = Path("/scratch/siddharth.mago/DIP_Project/baseline/baseline_metrics.csv")


# =========================
# Helper functions
# =========================

def to_float01(img):
    """Convert BGR uint image to float32 in [0,1]."""
    img = img.astype(np.float32)
    if img.size == 0:
        return img
    maxv = img.max()
    if maxv > 1.0:
        img /= 255.0
    return np.clip(img, 0.0, 1.0)


def compute_psnr(pred, gt):
    """PSNR for two float32 [0,1] images."""
    pred = to_float01(pred)
    gt = to_float01(gt)
    mse = np.mean((pred - gt) ** 2)
    if mse == 0:
        return float("inf")
    return 20 * np.log10(1.0) - 10 * np.log10(mse)


def compute_ssim(pred, gt):
    """
    SSIM using skimage.metrics.structural_similarity
    on RGB/BGR images in [0,1].
    """
    pred = to_float01(pred)
    gt = to_float01(gt)

    # skimage expects (H, W, C), float, channel_axis=-1
    return ssim(pred, gt, channel_axis=-1, data_range=1.0)


# =========================
# Main evaluation
# =========================

def main():
    pred_paths = sorted(PRED_DIR.glob("*.jpg")) + sorted(PRED_DIR.glob("*.JPG"))

    if len(pred_paths) == 0:
        print(f"No prediction images found in {PRED_DIR}")
        return

    psnr_list = []
    ssim_list = []
    rows = []

    for pred_path in pred_paths:
        stem = pred_path.stem  # e.g. "0"

        # Find matching GT
        gt_path = None
        for ext in [".JPG", ".jpg"]:
            cand = GT_DIR / f"{stem}{ext}"
            if cand.exists():
                gt_path = cand
                break

        if gt_path is None:
            print(f"[SKIP] No GT for {pred_path.name}")
            continue

        # Load images (BGR)
        pred = cv2.imread(str(pred_path), cv2.IMREAD_COLOR)
        gt   = cv2.imread(str(gt_path), cv2.IMREAD_COLOR)

        if pred is None or gt is None:
            print(f"[SKIP] Failed to read either pred or gt for {stem}")
            continue

        # Resize GT to pred size if needed
        if gt.shape[:2] != pred.shape[:2]:
            gt = cv2.resize(gt, (pred.shape[1], pred.shape[0]), interpolation=cv2.INTER_AREA)

        # Compute metrics
        p = compute_psnr(pred, gt)
        s = compute_ssim(pred, gt)

        psnr_list.append(p)
        ssim_list.append(s)

        print(f"{stem}: PSNR={p:.4f} dB, SSIM={s:.4f}")

        rows.append({"image": stem, "psnr": p, "ssim": s})

    print("\n=== EVALUATION SUMMARY ===")
    print("Images evaluated:", len(psnr_list))
    if len(psnr_list) > 0:
        print(f"Mean PSNR: {np.mean(psnr_list):.4f} dB")
        print(f"Mean SSIM: {np.mean(ssim_list):.4f}")

    if SAVE_CSV and len(rows) > 0:
        CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(CSV_PATH, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["image", "psnr", "ssim"])
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nPer-image metrics saved to: {CSV_PATH}")


if __name__ == "__main__":
    main()