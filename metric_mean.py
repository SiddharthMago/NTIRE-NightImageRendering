import pandas as pd

CSV_PATH = "pipeline-C/C2-metrics.csv"   # change if needed

def main():
    df = pd.read_csv(CSV_PATH)

    if len(df) == 0:
        print("CSV is empty — nothing to compute.")
        return

    mean_psnr = df["psnr"].mean()
    mean_ssim = df["ssim"].mean()
    std_psnr = df["psnr"].std()
    std_ssim = df["ssim"].std()

    print("=====" + CSV_PATH + " Metrics =====")
    print(f"Images processed: {len(df)}")
    print(f"Mean PSNR : {mean_psnr:.4f} dB")
    print(f"Std  PSNR : {std_psnr:.4f} dB")
    print(f"Mean SSIM : {mean_ssim:.4f}")
    print(f"Std  SSIM : {std_ssim:.4f}")

if __name__ == "__main__":
    main()