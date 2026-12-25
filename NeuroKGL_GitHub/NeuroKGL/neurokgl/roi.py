"""Extract the seven regional signal proxies from aligned NIfTI images."""
import numpy as np
from scipy.ndimage import binary_dilation


def extract(image, hospa, hocpa):
    import nibabel as nib
    sub, cortex = nib.load(hospa), nib.load(hocpa)
    scan = nib.as_closest_canonical(nib.load(image))
    for obj in [scan, cortex]:
        if obj.shape != sub.shape or not np.allclose(obj.affine, sub.affine, atol=.001):
            raise ValueError("Input volumes must already share the atlas grid")
    s, c = np.asarray(sub.dataobj), np.asarray(cortex.dataobj)
    vent = np.isin(s, [3, 14])
    masks = [
        np.isin(s, [9, 19]), np.isin(c, [34, 35, *range(8, 17), 37, 38]),
        np.isin(c, [1, 3, 4, 5, 6, 25, 28, 29, 33]),
        np.isin(c, [18, 19, 20, 21, 30, 31]),
        binary_dilation(vent, iterations=5) & ~vent,
        np.isin(s, [2, 13]), np.isin(s, [1, 12])]
    raw = scan.get_fdata(dtype=np.float32, caching='unchanged')
    if not np.isfinite(raw).all() or not raw.any() or not all(m.any() for m in masks):
        raise ValueError("Check input intensities and masks")
    hi = np.percentile(raw[raw != 0], 99)
    if hi <= 0:
        raise ValueError("Invalid intensity reference")
    return np.array([np.clip(raw[m]/hi, 0, 1).mean() for m in masks]), int(hi > 1.01)
