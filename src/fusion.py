import argparse
from pathlib import Path
import numpy as np
import nibabel as nib
from src.prepropess import register_to_t1
from src.dataManager import plot_overlay
from src.connectivity import (save_mean_b0, transform_tractogram, expand_labels, region_hits,
                              connectivity_matrix, save_bundles, plot_connectivity)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dmri", required=True)
    parser.add_argument("--grad", required=True)
    parser.add_argument("--tractogram", required=True)
    parser.add_argument("--t1-brain", required=True)
    parser.add_argument("--labels-t1", required=True)
    parser.add_argument("--out-dir", default="outputs/fusion")
    parser.add_argument("--dilate", type=float, default=2.0)
    parser.add_argument("--mode", choices=["endpoints", "all"], default="endpoints")
    return parser.parse_args()


def register_dmri(args, out):
    save_mean_b0(args.dmri, args.grad, out / "mean_b0.nii.gz")
    register_to_t1(out / "mean_b0.nii.gz", args.t1_brain, out / "mean_b0_in_t1.nii.gz", out / "dmri_to_t1.aff12.1D")
    plot_overlay(out / "mean_b0_in_t1.nii.gz", args.t1_brain, out / "fig_registration_dmri_t1.png")
    return transform_tractogram(args.tractogram, out / "dmri_to_t1.aff12.1D", out / "tractogram_t1.tck")


def find_connections(args, streamlines, out):
    img = nib.load(args.labels_t1)
    labels = expand_labels(np.asarray(img.dataobj).astype(np.int16), img.header.get_zooms()[:3], args.dilate)
    n_regions = int(labels.max())
    nib.save(nib.Nifti1Image(labels, img.affine), out / "regions_dilated_t1.nii.gz")
    hits = region_hits(streamlines, labels, img.affine, n_regions, args.mode)
    matrix = connectivity_matrix(hits)
    np.savetxt(out / f"connectivity_{args.mode}.txt", matrix, fmt="%d")
    print(matrix)
    plot_connectivity(matrix, f"Streamlines entre régions ({args.mode}, {args.dilate} mm)",
                      out / f"fig_connectivity_{args.mode}.png")
    save_bundles(streamlines, hits, out)


def main():
    args = parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    streamlines = register_dmri(args, out)
    find_connections(args, streamlines, out)


if __name__ == "__main__":
    main()
