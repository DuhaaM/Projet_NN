"""Défauts mesurés sur de vrais films numérisés et absents de degrade_film : grain de taille
variable, plaques, traînées verticales et compression vidéo. S'applique après degrade_film."""
import jax, jax.numpy as jnp
import numpy as np

# Matrice de quantification de luminance JPEG, proche de celles des codecs vidéo à blocs 8x8
Q = np.array([[16, 11, 10, 16, 24, 40, 51, 61], [12, 12, 14, 19, 26, 58, 60, 55],
               [14, 13, 16, 24, 40, 57, 69, 56], [14, 17, 22, 29, 51, 87, 80, 62],
               [18, 22, 37, 56, 68, 109, 103, 77], [24, 35, 55, 64, 81, 104, 113, 92],
               [49, 64, 78, 87, 103, 121, 120, 101], [72, 92, 95, 98, 112, 100, 103, 99]], np.float32) / 255
_n = np.arange(8)
DCT = np.array(np.sqrt(2 / 8) * np.cos(np.pi * (2 * _n[None] + 1) * _n[:, None] / 16)
                * np.where(_n[:, None] == 0, np.sqrt(0.5), 1), np.float32)      # orthonormale


def _lisser(b, sy, sx, r=5):
    """b (T, H, W) lissé (sigmas différents en y et x), ramené à un écart-type de 1."""
    t = jnp.arange(-r, r + 1)
    for axe, s in ((1, sy), (2, sx)):
        k = jnp.exp(-0.5 * (t / jnp.maximum(s, 1e-2)) ** 2)
        k = k / jnp.sqrt((k ** 2).sum())
        b = sum(k[i] * jnp.roll(b, i - r, axe) for i in range(2 * r + 1))
    return b


def _grossir(key, T, H, W, fy, fx):
    """Bruit (T, H, W) à gros motifs, d'environ fy x fx pixels."""
    n = jax.random.normal(key, (T, H // fy + 2, W // fx + 2))
    n = jax.image.resize(n, (T, (H // fy + 2) * fy, (W // fx + 2) * fx), "linear")
    return n[:, fy // 2:fy // 2 + H, fx // 2:fx // 2 + W]


def compresser(x, force, dy, dx):
    """x (T, H, W) : transformée en cosinus par blocs 8x8, coefficients arrondis, puis inverse.
    force : multiplie Q (0 = aucune perte). (dy, dx) : position de la grille, dans [0, 8)."""
    T, H, W = x.shape
    h, w = -(-(H + 8) // 8), -(-(W + 8) // 8)
    p = jnp.pad(x, ((0, 0), (8, h * 8 - H), (8, w * 8 - W)), mode="edge")
    p = jax.lax.dynamic_slice(p, (0, dy, dx), (T, h * 8, w * 8))
    b = p.reshape(T, h, 8, w, 8)
    c = jnp.einsum("ua,thawb,vb->thuwv", DCT, b, DCT)
    q = jnp.maximum(force, 1e-4) * Q[None, None, :, None, :]
    c = jnp.sign(c) * jnp.floor(jnp.abs(c) / q + 0.4) * q        # zone morte, comme un codec
    p = jnp.einsum("ua,thuwv,vb->thawb", DCT, c, DCT).reshape(T, h * 8, w * 8)
    # On retrouve x à la position (8 - dy, 8 - dx)
    return jax.lax.dynamic_slice(p, (0, 8 - dy, 8 - dx), (T, H, W))


def ajouter_defauts_reels(key, y, poids=1.0):
    """y : (T, H, W, 1), UNE séquence déjà passée par degrade_film. poids dans [0, 1] : intensité
    (0 : y rendu intact). Chaque défaut est présent dans une partie des séquences seulement."""
    k = jax.random.split(key, 14)
    u = lambda i, lo=0.0, hi=1.0: jax.random.uniform(k[i], minval=lo, maxval=hi)
    x = y[..., 0]
    T, H, W = x.shape
    grain = _lisser(jax.random.normal(k[0], x.shape), u(1, 0.5, 1.6), u(2, 0.5, 1.6))
    plaques = _grossir(k[3], T, H, W, 6, 4)
    plaques = jnp.sign(plaques) * jax.nn.relu(jnp.abs(plaques) - 0.5)       # surtout localisées
    trainees = _grossir(k[4], T, H, W, 12, 2)
    trainees = jnp.sign(trainees) * jax.nn.relu(jnp.abs(trainees) - 0.5)
    present = jax.random.bernoulli(k[5], jnp.array([0.7, 0.6, 0.5, 0.7]))
    a = poids * present
    bruit = a[0] * u(6, 0.0, 0.05) * grain + a[1] * u(7, 0.0, 0.05) * plaques \
        + a[2] * u(8, 0.0, 0.04) * trainees
    z = jnp.clip(x + bruit * (0.5 + jnp.sqrt(jnp.clip(x, 0, 1))), 0, 1)
    dy, dx = jax.random.randint(k[9], (2,), 0, 8)
    comp = compresser(z, a[3] * u(10, 0.1, 1.0), dy, dx)
    z = jnp.where(a[3] > 0, comp, z)
    return jnp.where(poids > 0, jnp.clip(z, 0, 1), x)[..., None]
