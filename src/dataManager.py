import sys
import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt

STEP_LABELS = {
    "raw": "Brut",
    "trimmed": "1. Retrait des TR",
    "tshift": "2. Slice timing",
    "skullstrip": "4. Skull strip",
    "smoothed": "6. Lissage spatial",
    "filtered": "7. Filtrage temporel",
}


def load_nii(path_data):
    img = nib.load(path_data)
    data = img.get_fdata(dtype=np.float32)
    return data

def load_txt(path_data):
    data = np.loadtxt(path_data, dtype=np.float32).reshape(-1)
    return data

def load_data(path_data, data_type):
    if data_type == 'nii':
        return load_nii(path_data)
    elif data_type == 'txt':
        return load_txt(path_data)
    else:
        raise ValueError(f"Unsupported data type: {data_type}")

def central_slices(volume):
    cx, cy, cz = np.array(volume.shape[:3]) // 2
    return [volume[cx, :, :], volume[:, cy, :], volume[:, :, cz]]

def plot_overlay(background_file, overlay_file, out_png):
    backgrounds = central_slices(load_nii(background_file))
    overlays = central_slices(load_nii(overlay_file))
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, bg, ov in zip(axes, backgrounds, overlays):
        ax.imshow(bg.T, origin="lower", cmap="gray")
        ax.contour(ov.T > 0, levels=[0.5], colors="red", linewidths=1, origin="lower")
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close()

def plot_preprocessing_steps(files, voxel, out_png):
    x, y, z = voxel
    n_total = load_nii(files["raw"]).shape[-1]
    fig, axes = plt.subplots(len(STEP_LABELS), 2, figsize=(12, 2.5 * len(STEP_LABELS)),
                             gridspec_kw={"width_ratios": [1, 3]})
    for row, (key, label) in zip(axes, STEP_LABELS.items()):
        data = load_nii(files[key])
        timeseries = data[x, y, z]
        row[0].imshow(data[:, :, z, data.shape[-1] // 2].T, origin="lower", cmap="gray")
        row[0].plot(x, y, "r+", markersize=10)
        row[0].set_title(label)
        row[0].axis("off")
        row[1].plot(np.arange(n_total - len(timeseries), n_total), timeseries)
        row[1].set_xlim(0, n_total)
    axes[-1, 1].set_xlabel("Volume (TR)")
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close()

def load_affine(path_data):
    return nib.load(path_data).affine

def save_nii(volume, affine, out_file):
    nib.save(nib.Nifti1Image(volume, affine), out_file)

def save_region_table(regions, out_file):
    header = "label n_voxels volume_mm3 r_max r_mean peak_i peak_j peak_k peak_x peak_y peak_z"
    fmt = ["%d", "%d", "%.0f", "%.3f", "%.3f", "%d", "%d", "%d", "%.1f", "%.1f", "%.1f"]
    np.savetxt(out_file, regions, fmt=fmt, header=header)
    print(header)
    np.savetxt(sys.stdout, regions, fmt=fmt)

def save_outputs(img, corr_map, mask_vol, labeled, out_2d, out_mask):
    nib.save(nib.Nifti1Image(mask_vol, img.affine, img.header), out_mask)
    proj = np.max(corr_map * mask_vol, axis=2)
    plt.figure(figsize=(6, 6))
    plt.imshow(proj.T, origin="lower", cmap="hot")
    plt.colorbar(label="r")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(out_2d, dpi=200)
    plt.close()
