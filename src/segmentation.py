from scipy.ndimage import label
import numpy as np

def compute_correlation(normalized_data, ideal):
    ideal_c = ideal - ideal.mean()
    ideal_norm = np.linalg.norm(ideal_c)
    ideal_u = ideal_c / (ideal_norm if ideal_norm != 0 else 1.0)
    corr_map = np.tensordot(normalized_data, ideal_u, axes=([-1], [0]))
    return corr_map

def segment_activations(corr_map, mask, threshold):
    active = (corr_map >= threshold) & mask
    labeled, n_regions = label(active)
    return active.astype(np.uint8), labeled, n_regions