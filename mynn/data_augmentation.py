import numpy as np
from scipy.ndimage import rotate, shift, zoom

class DataAugmenter:
    def __init__(self, rotation_range=15, shift_range=2, zoom_range=(0.9, 1.1)):
        self.rotation_range = rotation_range
        self.shift_range = shift_range
        self.zoom_range = zoom_range

    def __call__(self, images):
        original_ndim = images.ndim
        if original_ndim == 2:
            batch, dim = images.shape
            h = int(np.sqrt(dim))
            if h * h != dim:
                raise ValueError("Images are not square")
            images = images.reshape(batch, h, h)
        else:
            batch, h, w = images.shape
            if h != w:
                raise ValueError("Images must be square")

        out = np.zeros_like(images)
        for i in range(batch):
            img = images[i]
            angle = np.random.uniform(-self.rotation_range, self.rotation_range)
            img = rotate(img, angle, reshape=False, order=1, cval=0)
            sr = np.random.uniform(-self.shift_range, self.shift_range)
            sc = np.random.uniform(-self.shift_range, self.shift_range)
            img = shift(img, (sr, sc), order=1, cval=0)
            zf = np.random.uniform(*self.zoom_range)
            zoomed = zoom(img, zf, order=1)
            if zoomed.shape[0] >= h:
                start = (zoomed.shape[0] - h) // 2
                zoomed = zoomed[start:start+h, start:start+h]
            else:
                pad_before = (h - zoomed.shape[0]) // 2
                pad_after = h - zoomed.shape[0] - pad_before
                zoomed = np.pad(zoomed, ((pad_before, pad_after), (pad_before, pad_after)), constant_values=0)
            out[i] = zoomed
        if original_ndim == 2:
            out = out.reshape(batch, -1)
        return out