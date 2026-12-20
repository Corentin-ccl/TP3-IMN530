import sys
import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from pathlib import Path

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

def load_canonical(path_data):
    img = nib.as_closest_canonical(nib.load(path_data))
    return img.get_fdata(dtype=np.float32), np.array(img.header.get_zooms()[:3])

def project_labels(labels, corr_map, axis):
    scores = np.where(labels > 0, corr_map, -np.inf)
    deepest = np.expand_dims(np.argmax(scores, axis=axis), axis)
    return np.take_along_axis(labels, deepest, axis).squeeze(axis)

def plot_projections(corr_file, labels_file, mask_file, threshold, out_png):
    corr_map, zooms = load_canonical(corr_file)
    labels = load_canonical(labels_file)[0].astype(int)
    mask = load_canonical(mask_file)[0] > 0
    n_regions = labels.max()
    colors = ListedColormap(plt.get_cmap("tab10").colors[:n_regions])
    views = [("Sagittale (projection droite-gauche)", 0, 1, 2, "P", "A"),
             ("Coronale (projection avant-arrière)", 1, 0, 2, "G", "D"),
             ("Axiale (projection haut-bas)", 2, 0, 1, "G", "D")]
    fig, axes = plt.subplots(2, 3, figsize=(15, 10), layout="constrained")
    for col, (title, axis, h, v, left, right) in enumerate(views):
        aspect = zooms[v] / zooms[h]
        silhouette = mask.max(axis=axis).T
        corr_proj = np.max(np.where(mask, corr_map, 0), axis=axis).T
        label_proj = project_labels(labels, corr_map, axis).T
        top, bottom = axes[0, col], axes[1, col]
        top.imshow(silhouette, origin="lower", cmap="gray", vmax=3, aspect=aspect)
        shown = top.imshow(np.ma.masked_less(corr_proj, threshold), origin="lower", cmap="hot",
                           vmin=threshold, vmax=corr_map.max(), aspect=aspect)
        bottom.imshow(silhouette, origin="lower", cmap="gray", vmax=3, aspect=aspect)
        bottom.imshow(np.ma.masked_equal(label_proj, 0), origin="lower", cmap=colors,
                      vmin=0.5, vmax=n_regions + 0.5, aspect=aspect)
        for ax in (top, bottom):
            ax.contour(silhouette, levels=[0.5], colors="white", linewidths=0.8)
            ax.text(0.02, 0.5, left, transform=ax.transAxes, color="white", fontsize=14, va="center")
            ax.text(0.98, 0.5, right, transform=ax.transAxes, color="white", fontsize=14, va="center", ha="right")
            ax.axis("off")
        top.set_title(title)
    fig.colorbar(shown, ax=axes[0, :], orientation="horizontal", fraction=0.05, label="r (projection maximale)")
    handles = [Patch(color=colors(i), label=f"Région {i + 1}") for i in range(n_regions)]
    fig.legend(handles=handles, loc="outside lower center", ncol=n_regions, frameon=False)
    plt.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close()

def save_region_masks(labels_file, out_dir):
    img = nib.load(labels_file)
    labels = np.asarray(img.dataobj).astype(np.int16)
    for region in range(1, labels.max() + 1):
        nib.save(nib.Nifti1Image((labels == region).astype(np.uint8), img.affine),
                 Path(out_dir) / f"region_{region}_t1.nii.gz")
