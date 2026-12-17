import argparse
from anyio import Path
from src.dataManager import load_data, save_outputs

DATA_FOLDER = Path(__file__).parent.parent / "data"
OUTPUTS_FOLDER = Path(__file__).parent.parent / "outputs"
FRMI_FILE = DATA_FOLDER / "fmri.nii/fmri.nii"

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fmri", required=True)
    parser.add_argument("--ideal", required=True)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--out-2d", default="activation_2d.png")
    parser.add_argument("--out-mask", default="activation_mask.nii.gz")
    return parser.parse_args()

def main():
    # args = parse_args()
    # print(args)
    data_frmi = load_data(FRMI_FILE, "nii")
    print(f"fMRI data shape: {data_frmi.shape}")


if __name__ == "__main__":
    main()