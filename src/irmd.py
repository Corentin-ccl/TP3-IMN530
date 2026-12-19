import argparse
import nibabel as nib
from tensors import get_stats, load_irmd, estimate_tensors, save_tensors


def parse_args():
    parser = argparse.ArgumentParser(description="Parmetres IRMd")
    parser.add_argument("--irmd", required=True, help="Chemin vers dmri.nii")
    parser.add_argument("--grad", required=True, help="Chemin vers gradient_directions_b-values.txt")
    parser.add_argument("--out-dir", required=True, help="Dossier de sortie")
    parser.add_argument("--mask", default=None, help="Masque binaire optionnel (.nii.gz)")
    return parser.parse_args()


def main():
    args = parse_args()
    data, affine, b_vectors, b_values = load_irmd(args.irmd, args.grad)
    mask = nib.load(args.mask).get_fdata() > 0 if args.mask else None

    tensors = estimate_tensors(data, b_vectors, b_values, mask=mask)
    save_tensors(tensors, affine, args.out_dir)

    peaks, adc, fa, rgb = get_stats(tensors, affine, out_dir=args.out_dir)


if __name__ == "__main__":
    main()
