import argparse
from pathlib import Path
import numpy as np
from src.dataManager import (load_data, load_affine, plot_overlay, plot_preprocessing_steps,
                             save_nii, save_region_table, plot_projections, save_region_masks)
from src.prepropess import preprocess_fmri, output_files, normalize_timeseries, apply_registration
from src.segmentation import compute_correlation, correlation_pvalue, segment_activations, describe_regions


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fmri", required=True)
    parser.add_argument("--ideal", required=True)
    parser.add_argument("--t1", required=True)
    parser.add_argument("--out-dir", default="outputs")
    parser.add_argument("--skip-preprocess", action="store_true")
    parser.add_argument("--n-remove", type=int, default=3)
    parser.add_argument("--tpattern", default="alt+z")
    parser.add_argument("--fwhm", type=float, default=6.0)
    parser.add_argument("--highpass", type=float, default=0.01)
    parser.add_argument("--lowpass", type=float, default=0.1)
    parser.add_argument("--voxel", type=int, nargs=3, default=[24, 12, 24])
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--min-size", type=int, default=20)
    parser.add_argument("--dof", type=int, default=54)
    parser.add_argument("--out-corr", default="corr_map.nii.gz")
    parser.add_argument("--out-mask", default="regions_mask.nii.gz")
    parser.add_argument("--out-labels", default="regions_labels.nii.gz")
    parser.add_argument("--out-labels-t1", default="regions_labels_t1.nii.gz")
    parser.add_argument("--out-table", default="regions.txt")
    parser.add_argument("--out-2d", default="regions_2d.png")
    return parser.parse_args()


def run_preprocessing(args, out):
    files = preprocess_fmri(args.fmri, args.t1, args.out_dir, args.n_remove,
                            args.tpattern, args.fwhm, args.highpass, args.lowpass)
    plot_preprocessing_steps(files, args.voxel, out / "fig_preprocessing_steps.png")
    plot_overlay(files["mean_epi"], files["mask"], out / "fig_brain_mask.png")
    plot_overlay(files["mean_epi_in_t1"], files["t1_brain"], out / "fig_registration_t1.png")
    return files


def run_segmentation(args, files, out):
    data_fmri = load_data(files["filtered"], "nii")
    ideal = load_data(args.ideal, "txt")[args.n_remove:]
    mask = load_data(files["mask"], "nii") > 0
    affine = load_affine(files["filtered"])
    corr_map = compute_correlation(normalize_timeseries(data_fmri), ideal) * mask
    active, labeled, n_regions = segment_activations(corr_map, mask, args.threshold, args.min_size)
    print(f"r >= {args.threshold}: p = {correlation_pvalue(args.threshold, args.dof):.2e}, {n_regions} regions")
    save_nii(corr_map.astype(np.float32), affine, out / args.out_corr)
    save_nii(active, affine, out / args.out_mask)
    save_nii(labeled, affine, out / args.out_labels)
    save_region_table(describe_regions(labeled, corr_map, affine, n_regions), out / args.out_table)
    apply_registration(out / args.out_labels, files["matrix"], files["t1_brain"], out / args.out_labels_t1)
    return corr_map, labeled


def run_figures(args, files, out):
    plot_projections(out / args.out_corr, out / args.out_labels, files["mask"], args.threshold, out / args.out_2d)
    save_region_masks(out / args.out_labels_t1, out)


def main():
    args = parse_args()
    out = Path(args.out_dir)
    files = output_files(args.fmri, out) if args.skip_preprocess else run_preprocessing(args, out)
    run_segmentation(args, files, out)
    run_figures(args, files, out)


if __name__ == "__main__":
    main()
