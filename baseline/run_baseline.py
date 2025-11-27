import sys
from pathlib import Path

# Add repo to Python path
REPO_ROOT = Path(__file__).parent
sys.path.append(str(REPO_ROOT))

from demo.process_pngs import PNGProcessingDemo
from raw_prc_pipeline import expected_img_ext

# ====== PATHS ======
RAW_DIR = Path("/scratch/siddharth.mago/DIP_Project/data/raw")
OUT_DIR = Path("/scratch/siddharth.mago/DIP_Project/baseline/output")
OUT_DIR.mkdir(exist_ok=True)

# ====== CAMERA MATRIX (baseline default from repo) ======
CAMERA_MATRIX = [
    1.06835938, -0.29882812, -0.14257812,
   -0.43164062,  1.35546875,  0.05078125,
   -0.1015625,   0.24414062,  0.5859375
]

# ====== Create baseline pipeline ======
processor = PNGProcessingDemo(
    ie_method="gw",
    tone_mapping="Flash",
    denoising_flg=True,
    camera_matrix=CAMERA_MATRIX,
)

# ====== Collect input PNGs ======
png_paths = sorted(RAW_DIR.glob("*.png"))
out_paths = [OUT_DIR / p.with_suffix(expected_img_ext).name for p in png_paths]

print(f"Found {len(png_paths)} raw PNG files.")
print("Starting baseline processing...")

# ====== Run processing ======
for in_p, out_p in zip(png_paths, out_paths):
    
    # === SKIP IF ALREADY PROCESSED ===
    if out_p.exists():
        print(f"[SKIP] {out_p.name} already exists.")
        continue

    processor(in_p, out_p)
    print(f"Processed: {in_p.name} -> {out_p.name}")

print("DONE. Baseline results saved to:", OUT_DIR)
