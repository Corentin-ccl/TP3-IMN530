import numpy as np
import nibabel as nib


def load_irmd(irmd_path, gradient_path):
    img = nib.load(irmd_path)
    data = img.get_fdata(dtype=np.float32)
    grad = np.loadtxt(gradient_path)

    b_vectors = grad[:, :3].astype(np.float64)
    b_values = grad[:, 3].astype(np.float64)

    voxel_sizes = img.header.get_zooms()[:3]

    return data, img.affine, b_vectors, b_values, voxel_sizes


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
        mask = S0 > (0.05 * np.percentile(S0, 99))

    S0 = np.clip(S0[mask][:, None], epsilon, None)
    S = data[..., dti_idx][mask]

    X = -(1.0 / b[None, :]) * np.log(np.clip(S / S0, epsilon, None))
   
    M = build_M(b_vectors[dti_idx])
    M_pinv = np.linalg.inv(M.T @ M) @ M.T

    D = X @ M_pinv.T

    tensors = np.zeros(data.shape[:3] + (6,), dtype=np.float32)
    tensors[mask] = D.astype(np.float32)
    return tensors


def save_tensors(tensors, affine, out_dir):
    order = [0, 3, 5, 1, 2, 4]
    out = tensors[..., order].astype(np.float32)
    nib.save(nib.Nifti1Image(out, affine), out_dir + "/tensors.nii.gz")


def load_tensors_mrtrix(tensors_path):
    img = nib.load(tensors_path)
    tensors = img.get_fdata(dtype=np.float32)
    return tensors, img.affine


def decompose_tensors(tensors):
    shape_3d = tensors.shape[:3]
    mask = np.any(tensors != 0, axis=-1)
    d = tensors[mask]

    T = np.zeros((d.shape[0], 3, 3), dtype=np.float64)
    T[:, 0, 0] = d[:, 0]               # Dxx
    T[:, 0, 1] = T[:, 1, 0] = d[:, 1]  # Dxy
    T[:, 0, 2] = T[:, 2, 0] = d[:, 2]  # Dxz
    T[:, 1, 1] = d[:, 3]               # Dyy
    T[:, 1, 2] = T[:, 2, 1] = d[:, 4]  # Dyz
    T[:, 2, 2] = d[:, 5]               # Dzz

    values, vectors = np.linalg.eigh(T)
    values = np.clip(values, 0.0, None)

    values = values[:, ::-1]
    vectors = vectors[:, :, ::-1]

    Lambda = np.zeros(shape_3d + (3,), dtype=np.float32)
    E = np.zeros(shape_3d + (3, 3), dtype=np.float32)
    Lambda[mask] = values.astype(np.float32)
    E[mask] = vectors.astype(np.float32)

    return Lambda, E


def get_peaks(vectors):
    return vectors[..., 0].astype(np.float32)

def ADC(values):
    return np.mean(values, axis=-1).astype(np.float32)

def FA(values, eps=1e-12):
    l1 = values[..., 0]
    l2 = values[..., 1]
    l3 = values[..., 2]

    num = np.sqrt(0.5 * ((l1 - l2) ** 2 + (l2 - l3) ** 2 + (l3 - l1) ** 2))
    den = np.sqrt(l1 ** 2 + l2 ** 2 + l3 ** 2)

    fa = np.divide(num, den, out=np.zeros_like(num), where=den > eps)
    return fa.astype(np.float32)

def RGB(fa, peaks):
    rgb = fa[..., None] * np.abs(peaks) * 255.0
    return np.clip(rgb, 0, 255).astype(np.uint8)


def get_stats(tensors, affine, out_dir=None):
    Lambda, E = decompose_tensors(tensors)
    peaks = get_peaks(E)
    adc = ADC(Lambda)
    fa = FA(Lambda)
    rgb = RGB(fa, peaks)

    if out_dir is not None:
        save_stats(peaks, adc, fa, rgb, affine, out_dir=out_dir)

    return peaks, adc, fa, rgb


def save_stats(peaks, adc, fa, rgb, affine, out_dir):
    nib.save(nib.Nifti1Image(peaks, affine), f"{out_dir}/peaks.nii.gz")
    nib.save(nib.Nifti1Image(adc, affine), f"{out_dir}/ADC.nii.gz")
    nib.save(nib.Nifti1Image(fa, affine), f"{out_dir}/FA.nii.gz")
    nib.save(nib.Nifti1Image(rgb, affine), f"{out_dir}/RGB.nii.gz")