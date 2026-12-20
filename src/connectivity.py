from itertools import combinations
import numpy as np
import nibabel as nib
from nibabel.streamlines import ArraySequence, Tractogram
from scipy import ndimage
import matplotlib.pyplot as plt

LPS = np.diag([-1.0, -1.0, 1.0, 1.0])


def save_mean_b0(dmri_file, grad_file, out_file, b0_threshold=50.0):
    img = nib.load(dmri_file)
    b_values = np.loadtxt(grad_file)[:, 3]
    mean_b0 = img.get_fdata(dtype=np.float32)[..., b_values <= b0_threshold].mean(axis=-1)
    nib.save(nib.Nifti1Image(mean_b0, img.affine), out_file)


def load_afni_matrix(matrix_file):
    matrix = np.loadtxt(matrix_file, comments="#").reshape(3, 4)
    return np.vstack([matrix, [0, 0, 0, 1]])


def source_to_base(matrix_file):
    return LPS @ np.linalg.inv(load_afni_matrix(matrix_file)) @ LPS


def transform_tractogram(tractogram_file, matrix_file, out_file):
    streamlines = nib.streamlines.load(tractogram_file).streamlines
    transform = source_to_base(matrix_file)
    points = np.c_[streamlines.get_data(), np.ones(len(streamlines.get_data()))] @ transform.T
    moved = ArraySequence()
    moved._data = points[:, :3].astype(np.float32)
    moved._offsets = streamlines._offsets.copy()
    moved._lengths = streamlines._lengths.copy()
    nib.streamlines.save(Tractogram(moved, affine_to_rasmm=np.eye(4)), out_file)
    return moved


def expand_labels(labels, voxel_size, distance_mm):
    distance, nearest = ndimage.distance_transform_edt(labels == 0, sampling=voxel_size, return_indices=True)
    expanded = labels[tuple(nearest)]
    return np.where(distance <= distance_mm, expanded, 0)


def points_to_labels(points, labels, affine):
    index = np.rint(np.c_[points, np.ones(len(points))] @ np.linalg.inv(affine).T)[:, :3].astype(int)
    inside = np.all((index >= 0) & (index < labels.shape), axis=1)
    found = np.zeros(len(points), dtype=labels.dtype)
    found[inside] = labels[tuple(index[inside].T)]
    return found


def region_hits(streamlines, labels, affine, n_regions, mode):
    offsets, lengths = streamlines._offsets, streamlines._lengths
    if mode == "endpoints":
        points = streamlines.get_data()[np.r_[offsets, offsets + lengths - 1]]
        ids = np.tile(np.arange(len(offsets)), 2)
    else:
        points = streamlines.get_data()
        ids = np.repeat(np.arange(len(offsets)), lengths)
    found = points_to_labels(points, labels, affine)
    hits = np.zeros((len(offsets), n_regions + 1), dtype=bool)
    hits[ids, found] = True
    return hits[:, 1:]


def connectivity_matrix(hits):
    as_int = hits.astype(np.int32)
    return as_int.T @ as_int


def save_bundles(streamlines, hits, out_dir):
    for a, b in combinations(range(hits.shape[1]), 2):
        selected = np.flatnonzero(hits[:, a] & hits[:, b])
        if selected.size:
            bundle = Tractogram(streamlines[selected], affine_to_rasmm=np.eye(4))
            nib.streamlines.save(bundle, out_dir / f"bundle_{a + 1}_{b + 1}.tck")


def plot_connectivity(matrix, title, out_png):
    shown = matrix.astype(float)
    np.fill_diagonal(shown, np.nan)
    names = [str(i) for i in range(1, len(matrix) + 1)]
    fig, ax = plt.subplots(figsize=(6, 5))
    image = ax.imshow(np.log10(1 + shown), cmap="viridis")
    for (i, j), value in np.ndenumerate(matrix):
        if i != j:
            ax.text(j, i, int(value), ha="center", va="center", color="white" if value < np.nanmax(shown) / 2 else "black", fontsize=8)
    ax.set_xticks(range(len(names)), names)
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("Région")
    ax.set_ylabel("Région")
    ax.set_title(title)
    fig.colorbar(image, label="log10(1 + nombre de streamlines)")
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.close()
