import os
import zipfile
from glob import glob

# -------- CONFIGURE THIS --------
OUTPUT_DIR = "ML-D/D_output"   # folder containing PNGs
ZIP_NAME = "D_outputs.zip"
# --------------------------------

def main():
    # Find all PNGs
    pngs = sorted(
        glob(os.path.join(OUTPUT_DIR, "*.jpg")),
        key=lambda p: int(os.path.splitext(os.path.basename(p))[0])
    )

    if len(pngs) == 0:
        print("No PNG files found.")
        return

    # Take first 150
    selected = pngs

    print(f"Found {len(pngs)} PNGs, zipping first 150 into {ZIP_NAME}...")

    # Create ZIP
    with zipfile.ZipFile(ZIP_NAME, "w", zipfile.ZIP_DEFLATED) as zipf:
        for path in selected:
            filename = os.path.basename(path)
            zipf.write(path, arcname=filename)

    print(f"✔️  Done! Created {ZIP_NAME} with {len(selected)} files.")

if __name__ == "__main__":
    main()