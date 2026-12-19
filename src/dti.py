import numpy as np
import nibabel as nib


def load_irmd(irmd_path, gradient_path):
    img = nib.load(irmd_path)
    data = img.get_fdata(dtype=np.float32)
    grad = np.loadtxt(gradient_path)

    b_vectors = grad[:, :3].astype(np.float64)
    b_values = grad[:, 3].astype(np.float64)
    return data, img.affine, b_vectors, b_values


def build_M(b_vectors):
    q_norms = np.linalg.norm(b_vectors, axis=1, keepdims=True)
    g = np.divide(b_vectors, q_norms, out=np.zeros_like(b_vectors), where=q_norms > 0)

    M = np.column_stack([
        g[:, 0] ** 2,
        2.0 * g[:, 0] * g[:, 1],
        2.0 * g[:, 0] * g[:, 2],
        g[:, 1] ** 2,
        2.0 * g[:, 1] * g[:, 2],
        g[:, 2] ** 2,
    ])
    return M


def estimate_tensors(data, b_vectors, b_values, mask=None, b0_threshold=50.0, epsilon=1e-6):
    b0_idx = b_values <= b0_threshold
    dti_idx = ~b0_idx

    if not np.any(b0_idx):
        raise ValueError("Aucun b=0 trouvé")

    S0 = np.mean(data[..., b0_idx], axis=-1)
    b = b_values[dti_idx]

    if mask is None:
        mask = S0 > epsilon

    S0 = np.clip(S0[mask][:, None], epsilon, None)
    S = data[..., dti_idx][mask]

    X = -(1.0 / b[None, :]) * np.log(np.clip(S / S0, epsilon, None))
   
    M = build_M(b_vectors[dti_idx])
    M_pinv = np.linalg.inv(M.T @ M) @ M.T

    D = X @ M_pinv.T

    tensors = np.zeros(data.shape[:3] + (6,), dtype=np.float32)
    tensors[mask] = D.astype(np.float32)
    return tensors


def save_tensors(tensors, affine, out_path):
    order = [0, 3, 5, 1, 2, 4]
    out = tensors[..., order].astype(np.float32)
    nib.save(nib.Nifti1Image(out, affine), out_path)
