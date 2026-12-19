from scipy import ndimage
from scipy.stats import t as student_t
import numpy as np


def compute_correlation(normalized_data, ideal):
    ideal_c = ideal - ideal.mean()
    ideal_norm = np.linalg.norm(ideal_c)
    ideal_u = ideal_c / (ideal_norm if ideal_norm != 0 else 1.0)
    corr_map = np.tensordot(normalized_data, ideal_u, axes=([-1], [0]))
    return corr_map


def correlation_pvalue(r, dof):
    t_value = r * np.sqrt((dof - 2) / (1 - r ** 2))
    return 2 * student_t.sf(t_value, dof - 2)


def remove_small_clusters(labeled, min_size):
    sizes = np.bincount(labeled.ravel())
    sizes[0] = 0
    order = np.argsort(-sizes, kind="stable")
    kept = order[sizes[order] >= min_size]
    new_labels = np.zeros(sizes.size, dtype=np.int16)
    new_labels[kept] = np.arange(1, kept.size + 1)
    return new_labels[labeled], kept.size


def segment_activations(corr_map, mask, threshold, min_size):
    active = (corr_map >= threshold) & mask
    labeled, _ = ndimage.label(active)
    labeled, n_regions = remove_small_clusters(labeled, min_size)
    return (labeled > 0).astype(np.uint8), labeled, n_regions


def describe_regions(labeled, corr_map, affine, n_regions):
    index = np.arange(1, n_regions + 1)
    sizes = np.bincount(labeled.ravel(), minlength=n_regions + 1)[1:]
    volumes = sizes * abs(np.linalg.det(affine[:3, :3]))
    r_max = ndimage.maximum(corr_map, labeled, index)
    r_mean = ndimage.mean(corr_map, labeled, index)
    peaks = np.array(ndimage.maximum_position(corr_map, labeled, index)).reshape(-1, 3)
    peaks_mm = (np.c_[peaks, np.ones(n_regions)] @ affine.T)[:, :3]
    return np.c_[index, sizes, volumes, r_max, r_mean, peaks, peaks_mm]
