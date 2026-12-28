import jax, jax.numpy as jnp


# --- PSNR ---------------------------------------------------------------------
def psnr(x, y):
    """PSNR en dB, images dans [0, 1]. x, y : (..., H, W, C) -> un score par image (...)."""
    mse = jnp.mean((x - y) ** 2, axis=(-3, -2, -1))
    return 10 * jnp.log10(1.0 / jnp.maximum(mse, 1e-12))


# --- SSIM ---------------------------------------------------------------------
def _gauss_1d(sigma=1.5, r=5):
    t = jnp.arange(-r, r + 1, dtype=jnp.float32)
    g = jnp.exp(-0.5 * (t / sigma) ** 2)
    return g / g.sum()


def _filtre(img, g):
    """Moyenne locale gaussienne, convolution séparable 'VALID' : img (N, H, W) -> (N, H-2r, W-2r).
    En ne gardant que l'intérieur, on retrouve exactement skimage, qui filtre avec reflet
    puis rogne r pixels sur chaque bord."""
    r = (g.shape[0] - 1) // 2
    H, W = img.shape[1], img.shape[2]
    img = sum(g[i] * img[:, i:i + H - 2 * r] for i in range(2 * r + 1))
    return sum(g[i] * img[:, :, i:i + W - 2 * r] for i in range(2 * r + 1))


def ssim(x, y, sigma=1.5, K1=0.01, K2=0.03):
    """SSIM de Wang et al. (2004), fenêtre gaussienne 11×11 de sigma 1,5, images dans [0, 1].
    x, y : (..., H, W, C) -> un score par image (...), moyenne sur les canaux.
    Équivaut à skimage.metrics.structural_similarity(..., data_range=1, gaussian_weights=True,
    sigma=1.5, use_sample_covariance=False)."""
    lead, (H, W, C) = x.shape[:-3], x.shape[-3:]
    a = jnp.moveaxis(x, -1, -3).reshape(-1, H, W)          # (N·C, H, W)
    b = jnp.moveaxis(y, -1, -3).reshape(-1, H, W)
    g = _gauss_1d(sigma, int(3.5 * sigma + 0.5))
    C1, C2 = (K1 * 1.0) ** 2, (K2 * 1.0) ** 2
    mx, my = _filtre(a, g), _filtre(b, g)
    vx = _filtre(a * a, g) - mx ** 2
    vy = _filtre(b * b, g) - my ** 2
    cxy = _filtre(a * b, g) - mx * my
    carte = ((2 * mx * my + C1) * (2 * cxy + C2)) / ((mx ** 2 + my ** 2 + C1) * (vx + vy + C2))
    return carte.mean(axis=(-2, -1)).reshape(*lead, C).mean(-1)


# --- Vérification contre scikit-image ----------------------------------------
if __name__ == "__main__":
    import numpy as np
    from skimage.metrics import peak_signal_noise_ratio, structural_similarity

    key = jax.random.PRNGKey(0)
    k1, k2 = jax.random.split(key)
    x = jax.random.uniform(k1, (6, 64, 64, 1))
    x = 0.25 * (x + jnp.roll(x, 1, 1) + jnp.roll(x, 1, 2) + jnp.roll(x, (1, 1), (1, 2)))  # un peu de structure
    y = jnp.clip(x + 0.08 * jax.random.normal(k2, x.shape), 0, 1)

    p_jax, s_jax = np.asarray(psnr(x, y)), np.asarray(ssim(x, y))
    xn, yn = np.asarray(x, np.float64), np.asarray(y, np.float64)
    p_sk = np.array([peak_signal_noise_ratio(a, b, data_range=1) for a, b in zip(xn, yn)])
    s_sk = np.array([structural_similarity(a[..., 0], b[..., 0], data_range=1, gaussian_weights=True,
                                           sigma=1.5, use_sample_covariance=False)
                     for a, b in zip(xn, yn)])
    print("PSNR jax    ", np.round(p_jax, 4))
    print("PSNR skimage", np.round(p_sk, 4))
    print("SSIM jax    ", np.round(s_jax, 5))
    print("SSIM skimage", np.round(s_sk, 5))
    print("écart max PSNR %.2e dB | écart max SSIM %.2e"
          % (np.abs(p_jax - p_sk).max(), np.abs(s_jax - s_sk).max()))
