import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt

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