import argparse
import nibabel as nib
from tensors import get_stats, load_irmd, estimate_tensors, save_tensors
from tracto import save_streamlines, tractography


def parse_args():
    parser = argparse.ArgumentParser(description="Parmetres IRMd")
    parser.add_argument("--irmd", required=True, help="Chemin vers dmri.nii")
    parser.add_argument("--grad", required=True, help="Chemin vers gradient_directions_b-values.txt")
    parser.add_argument("--out-dir", required=True, help="Dossier de sortie")
    parser.add_argument("--mask", default=None, help="Masque binaire optionnel (.nii.gz)")
    return parser.parse_args()


def main():
    args = parse_args()
    data, affine, b_vectors, b_values, voxel_sizes = load_irmd(args.irmd, args.grad)
    mask = nib.load(args.mask).get_fdata() > 0 if args.mask else None

    tensors = estimate_tensors(data, b_vectors, b_values, mask=mask)
    save_tensors(tensors, affine, args.out_dir)

    peaks, adc, fa, rgb = get_stats(tensors, affine, out_dir=args.out_dir)

    streamlines = tractography(peaks, fa, voxel_sizes, treshold_fa=0.2, treshold_track=0.1,
                            step=0.5, max_angle=30.0, min_length=10.0, max_length=200.0,
                            n_seeds=100_000, batch_size=10_000)
    save_streamlines(streamlines, nib.load(args.irmd), args.out_dir)


if __name__ == "__main__":
    main()
