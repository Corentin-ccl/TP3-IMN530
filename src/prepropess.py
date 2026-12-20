import subprocess
from pathlib import Path
import numpy as np


def run_afni(cmd):
    cmd = [str(c) for c in cmd]
    print(" ".join(cmd))
    subprocess.run(cmd, check=True)


def remove_first_volumes(in_file, out_file, n_remove):
    run_afni(["3dTcat", "-overwrite", "-prefix", out_file, f"{in_file}[{n_remove}..$]"])


def slice_timing_correction(in_file, out_file, tpattern):
    run_afni(["3dTshift", "-overwrite", "-tpattern", tpattern, "-prefix", out_file, in_file])


def compute_brain_mask(in_file, out_file):
    run_afni(["3dAutomask", "-overwrite", "-prefix", out_file, in_file])


def apply_mask(in_file, mask_file, out_file):
    run_afni(["3dcalc", "-overwrite", "-a", in_file, "-b", mask_file,
              "-expr", "a*step(b)", "-prefix", out_file])


def skull_strip_t1(t1_file, out_file):
    run_afni(["3dSkullStrip", "-overwrite", "-input", t1_file, "-prefix", out_file])


def compute_mean_volume(in_file, out_file):
    run_afni(["3dTstat", "-overwrite", "-mean", "-prefix", out_file, in_file])


def register_to_t1(mean_file, t1_file, out_file, matrix_file):
    run_afni(["3dAllineate", "-overwrite", "-base", t1_file, "-source", mean_file,
              "-cost", "lpc", "-warp", "shift_rotate", "-cmass", "-source_automask",
              "-1Dmatrix_save", matrix_file, "-prefix", out_file])


def apply_registration(in_file, matrix_file, master_file, out_file):
    run_afni(["3dAllineate", "-overwrite", "-1Dmatrix_apply", matrix_file, "-master", master_file,
              "-final", "NN", "-input", in_file, "-prefix", out_file])


def spatial_smoothing(in_file, mask_file, out_file, fwhm):
    run_afni(["3dBlurInMask", "-overwrite", "-input", in_file, "-mask", mask_file,
              "-FWHM", fwhm, "-prefix", out_file])


def temporal_filtering(in_file, mask_file, out_file, highpass, lowpass):
    run_afni(["3dTproject", "-overwrite", "-input", in_file, "-mask", mask_file,
              "-polort", 2, "-passband", highpass, lowpass, "-prefix", out_file])


def output_files(fmri_file, out_dir):
    out = Path(out_dir)
    return {
        "raw": Path(fmri_file),
        "trimmed": out / "1_trimmed.nii.gz",
        "tshift": out / "2_tshift.nii.gz",
        "mask": out / "4_brain_mask.nii.gz",
        "skullstrip": out / "4_skullstrip.nii.gz",
        "t1_brain": out / "5_t1_brain.nii.gz",
        "mean_epi": out / "5_mean_epi.nii.gz",
        "mean_epi_in_t1": out / "5_mean_epi_in_t1.nii.gz",
        "matrix": out / "5_fmri_to_t1.aff12.1D",
        "smoothed": out / "6_smoothed.nii.gz",
        "filtered": out / "7_filtered.nii.gz",
    }


def preprocess_fmri(fmri_file, t1_file, out_dir, n_remove, tpattern, fwhm, highpass, lowpass):
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    files = output_files(fmri_file, out_dir)
    remove_first_volumes(files["raw"], files["trimmed"], n_remove)
    slice_timing_correction(files["trimmed"], files["tshift"], tpattern)
    compute_brain_mask(files["tshift"], files["mask"])
    apply_mask(files["tshift"], files["mask"], files["skullstrip"])
    skull_strip_t1(t1_file, files["t1_brain"])
    compute_mean_volume(files["skullstrip"], files["mean_epi"])
    register_to_t1(files["mean_epi"], files["t1_brain"], files["mean_epi_in_t1"], files["matrix"])
    spatial_smoothing(files["skullstrip"], files["mask"], files["smoothed"], fwhm)
    temporal_filtering(files["smoothed"], files["mask"], files["filtered"], highpass, lowpass)
    return files


def normalize_timeseries(data):
    centered = data - data.mean(axis=-1, keepdims=True)
    norms = np.linalg.norm(centered, axis=-1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return centered / norms
