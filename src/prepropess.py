import numpy as np

def preprocess_fmri(data, mask_percentile=20):
    mean_vol = data.mean(axis=-1)
    mask = mean_vol > np.percentile(mean_vol, mask_percentile)
    centered = data - data.mean(axis=-1, keepdims=True)
    norms = np.linalg.norm(centered, axis=-1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    normalized = centered / norms
    return normalized, mask