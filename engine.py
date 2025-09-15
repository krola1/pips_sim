import numpy as np
try:
    from scipy.signal import convolve2d as _conv2d
    _HAVE_SCIPY = True
except Exception:
    _HAVE_SCIPY = False

def pip_grid(positions, rows, cols):
    g = np.zeros((rows, cols), dtype=float)
    for r, c in positions:
        g[r, c] += 1.0
    return g

def conv2d_same(arr, kernel):
    if _HAVE_SCIPY:
        return _conv2d(arr, kernel, mode='same', boundary='fill', fillvalue=0.0)
    kh, kw = kernel.shape
    pad_h, pad_w = kh // 2, kw // 2
    padded = np.pad(arr, ((pad_h, pad_h), (pad_w, pad_w)), mode='constant')
    out = np.zeros_like(arr, dtype=float)
    kf = np.flipud(np.fliplr(kernel))
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            window = padded[i:i + kh, j:j + kw]
            out[i, j] = float(np.sum(window * kf))
    return out

def field_grid(base, pip_positions, kernel, rows, cols):
    g = pip_grid(pip_positions, rows, cols)
    return base + conv2d_same(g, kernel)
