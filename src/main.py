import argparse
from pathlib import Path
from src.dataManager import load_data, plot_overlay, plot_preprocessing_steps
from src.prepropess import preprocess_fmri


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fmri", required=True)
    parser.add_argument("--ideal", required=True)
    parser.add_argument("--t1", required=True)
    parser.add_argument("--out-dir", default="outputs")
    parser.add_argument("--n-remove", type=int, default=3)
    parser.add_argument("--tpattern", default="alt+z")
    parser.add_argument("--fwhm", type=float, default=6.0)
    parser.add_argument("--highpass", type=float, default=0.01)
    parser.add_argument("--lowpass", type=float, default=0.1)
    parser.add_argument("--voxel", type=int, nargs=3, default=[24, 12, 24])
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--out-2d", default="activation_2d.png")
    parser.add_argument("--out-mask", default="activation_mask.nii.gz")
    return parser.parse_args()


def main():
    args = parse_args()
    out = Path(args.out_dir)
    files = preprocess_fmri(args.fmri, args.t1, args.out_dir, args.n_remove,
                            args.tpattern, args.fwhm, args.highpass, args.lowpass)
    plot_preprocessing_steps(files, args.voxel, out / "fig_preprocessing_steps.png")
    plot_overlay(files["mean_epi"], files["mask"], out / "fig_brain_mask.png")
    plot_overlay(files["mean_epi_in_t1"], files["t1_brain"], out / "fig_registration_t1.png")
    data_fmri = load_data(files["filtered"], "nii")
    print(f"fMRI data shape: {data_fmri.shape}")


if __name__ == "__main__":
    main()
