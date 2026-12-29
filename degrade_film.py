import math
import jax, jax.numpy as jnp
from jax.scipy.ndimage import map_coordinates

LUM = jnp.array([0.299, 0.587, 0.114])          # poids de la luminance (Rec. 601)


# --- Outils -------------------------------------------------------------------
def _blur(n):  # lissage 2x2 bon marché sur (B, T, H, W, C) -> grain corrélé spatialement
    return 0.25 * (n + jnp.roll(n, 1, 2) + jnp.roll(n, 1, 3) + jnp.roll(n, (1, 1), (2, 3)))


def _noyau(sigma, r):
    """Noyaux gaussiens 1D normalisés. sigma : (B,) -> (B, 2r+1). sigma ~ 0 donne un Dirac."""
    t = jnp.arange(-r, r + 1)
    s = jnp.maximum(sigma, 1e-3)[:, None]
    k = jnp.exp(-0.5 * (t / s) ** 2)
    return k / k.sum(-1, keepdims=True)


def _conv_sep(x, k):
    """Convolution séparable de x (B, T, H, W, C) par k (B, 2r+1), un noyau par séquence.
    Bords par réplication (pas de repliement de l'image sur elle-même)."""
    r = (k.shape[1] - 1) // 2
    H, W = x.shape[2], x.shape[3]
    w = lambda i: k[:, i][:, None, None, None, None]
    xp = jnp.pad(x, ((0, 0), (0, 0), (r, r), (0, 0), (0, 0)), mode="edge")
    x = sum(w(i) * xp[:, :, i:i + H] for i in range(2 * r + 1))
    xp = jnp.pad(x, ((0, 0), (0, 0), (0, 0), (r, r), (0, 0)), mode="edge")
    return sum(w(i) * xp[:, :, :, i:i + W] for i in range(2 * r + 1))


def _taches(key, shape, p, taille, R=6):
    """Opacité (B, T, H, W, 1) de taches de saleté : taille variable, forme irrégulière,
    bords flous, opacité partielle. Une graine d'amplitude a donne une tache de rayon
    ~ taille * sqrt(2 ln 2a), donc de 0 à ~1,7 * taille pixels."""
    B, T, H, W, _ = shape
    k = jax.random.split(key, 4)
    s = (B, T, H, W, 1)
    graines = (jax.random.uniform(k[0], s) < p) * jax.random.uniform(k[1], s, minval=0.5, maxval=2.0)
    g = _noyau(jnp.full((B,), taille), R)
    d = _conv_sep(graines, g) / (g[:, R] ** 2)[:, None, None, None, None]   # pic = amplitude
    irr = 1 + 0.8 * _blur(jax.random.normal(k[2], s))                      # contours irréguliers
    alpha = jnp.clip((d * irr - 0.35) / 0.3, 0, 1)
    opac = 0.75 + 0.25 * jnp.tanh(3 * _blur(_blur(jax.random.normal(k[3], s))))  # 0,5 .. 1
    return alpha * opac


def _poils(key, B, T, H, W, p_hair, K=16):
    """Opacité (B, T, H, W, 1) d'au plus un poil (fibre courbe et fine) par image."""
    k = jax.random.split(key, 6)
    on = jax.random.uniform(k[0], (B, T)) < p_hair
    p0 = jax.random.uniform(k[1], (B, T, 2)) * jnp.array([H, W])
    ang = jax.random.uniform(k[2], (B, T), maxval=2 * math.pi)
    courbure = 2.0 * jax.random.normal(k[3], (B, T))                       # rad sur toute la longueur
    L = jax.random.uniform(k[4], (B, T), minval=0.1, maxval=0.4) * min(H, W)
    larg = jax.random.uniform(k[5], (B, T), minval=0.4, maxval=0.9)
    s = jnp.linspace(0, 1, K)
    th = ang[..., None] + courbure[..., None] * s                          # (B, T, K)
    pas = (L / (K - 1))[..., None]
    pts = p0[:, :, None] + jnp.cumsum(jnp.stack([pas * jnp.sin(th), pas * jnp.cos(th)], -1), 2)
    yy = jnp.arange(H, dtype=jnp.float32)[:, None]
    xx = jnp.arange(W, dtype=jnp.float32)[None, :]
    d2 = jnp.full((B, T, H, W), jnp.inf)
    for i in range(K - 1):                                                 # distance au segment i
        a, b = pts[:, :, i], pts[:, :, i + 1]                              # (B, T, 2)
        ab = b - a
        ay = a[..., 0][..., None, None]; ax = a[..., 1][..., None, None]
        aby = ab[..., 0][..., None, None]; abx = ab[..., 1][..., None, None]
        t = jnp.clip(((yy - ay) * aby + (xx - ax) * abx) / (aby ** 2 + abx ** 2 + 1e-6), 0, 1)
        d2 = jnp.minimum(d2, (yy - ay - t * aby) ** 2 + (xx - ax - t * abx) ** 2)
    alpha = jnp.exp(-d2 / (2 * larg[..., None, None] ** 2)) * on[..., None, None]
    return 0.8 * alpha[..., None]


def _translater(im, s):
    """Translation sous-pixel de im (H, W, C) par s = (dy, dx), interpolation bilinéaire,
    bords répliqués (pas de repliement comme avec jnp.roll)."""
    H, W, C = im.shape
    yy, xx = jnp.mgrid[0:H, 0:W].astype(jnp.float32)
    coords = [yy - s[0], xx - s[1]]
    return jnp.stack([map_coordinates(im[..., c], coords, order=1, mode="nearest")
                      for c in range(C)], -1)


# --- Simulateur ---------------------------------------------------------------
def degrade_film(key, x, p_dust=4e-4, dust_size=1.5, p_dark=0.7, p_hair=0.05,
                 grain=0.06, flicker=0.08, vignette=0.2,
                 p_scratch=0.5, n_scratch=3, max_shift=2.0,
                 blur=1.0, fade=0.3, cast=0.05, recentrer=False, renvoyer_decalages=False):
    """x : (B, T, H, W, C) propre dans [0, 1], C = 1 (gris) ou 3 (RGB) -> version 'vieille pellicule'.

    Tous les paramètres sauf n_scratch (nombre max de rayures, entier Python) peuvent être des
    scalaires tirés au hasard sous jit. Les intensités 'blur', 'fade', 'vignette' sont des maxima :
    la valeur effective est tirée par séquence entre 0 et ce maximum.

    recentrer (booléen Python) : exprime le tremblement par rapport à l'image centrale T // 2, qui
    ne bouge plus ; les voisines gardent les mêmes écarts entre elles. À utiliser quand la cible
    est l'image centrale propre : sa position d'origine serait sinon impossible à deviner.
    renvoyer_decalages : renvoie aussi les décalages (dy, dx) appliqués, de forme (B, T, 2).

    Ordre physique : prise de vue (flou) -> vieillissement chimique (couleurs) -> exposition
    (scintillement) -> pellicule (grain, saleté, poils, rayures) -> projection/numérisation
    (tremblement de toute la pellicule, puis vignettage de l'optique)."""
    B, T, H, W, C = x.shape
    k = jax.random.split(key, 24)
    seq = lambda i, *s: jax.random.uniform(k[i], (B,) + s)                 # un tirage par séquence

    # 1. flou de mise au point / optique : gaussien, sigma dans [0, blur] par séquence
    y = _conv_sep(x, _noyau(blur * seq(0), 4))

    # 2. couleurs passées (RGB seulement) : désaturation + dominante par canal
    if C == 3:
        lum = (y * LUM).sum(-1, keepdims=True)
        sat = 1 - fade * seq(1)[:, None, None, None, None]
        y = lum + sat * (y - lum)
        gain = 1 + cast * jax.random.normal(k[2], (B, 1, 1, 1, 3))
        y = gain * y + 0.5 * cast * jax.random.normal(k[3], (B, 1, 1, 1, 3))

    # 3. scintillement : gain et décalage par image, plus une légère pente spatiale
    yy = jnp.linspace(-0.5, 0.5, H)[:, None, None]
    xx = jnp.linspace(-0.5, 0.5, W)[None, :, None]
    a = 1 + flicker * jax.random.normal(k[4], (B, T, 1, 1, 1))
    b = 0.5 * flicker * jax.random.normal(k[5], (B, T, 1, 1, 1))
    gy, gx = 0.5 * flicker * jax.random.normal(k[6], (2, B, T, 1, 1, 1))
    y = (a + gy * yy + gx * xx) * y + b

    # 4. grain : bruit corrélé spatialement, plus fort dans les tons moyens ;
    #    en couleur, une part commune (luminance) et une part propre à chaque couche
    n = _blur(_blur(jax.random.normal(k[7], (B, T, H, W, 1)))) * 2.0
    if C == 3:
        n = n + 0.5 * _blur(_blur(jax.random.normal(k[8], x.shape))) * 2.0
    y = y + grain * n * (0.5 + jnp.sqrt(jnp.clip(x, 0, 1)))

    # 5. saleté : taches sombres (sur la copie inversible) ou claires, indépendantes par image
    a_noir = _taches(k[9], x.shape, p_dust * p_dark, dust_size)
    a_blanc = _taches(k[10], x.shape, p_dust * (1 - p_dark), dust_size)
    v_noir = jax.random.uniform(k[11], (B, T, 1, 1, 1), minval=0.0, maxval=0.15)
    v_blanc = jax.random.uniform(k[12], (B, T, 1, 1, 1), minval=0.85, maxval=1.0)
    y = y * (1 - a_noir) + v_noir * a_noir
    y = y * (1 - a_blanc) + v_blanc * a_blanc

    # 6. poils / fibres : fins, courbes, sombres
    a_poil = _poils(k[13], B, T, H, W, p_hair)
    y = y * (1 - a_poil) + 0.05 * a_poil

    # 7. rayures verticales : jusqu'à n_scratch par séquence, persistantes avec dérive et
    #    petit sautillement, largeur et intensité variables, claires ou sombres, parfois partielles
    n_s = n_scratch
    c0 = jax.random.uniform(k[14], (B, n_s), maxval=W)
    drift = jax.random.uniform(k[15], (B, n_s), minval=-0.3, maxval=0.3)
    ct = c0[:, None] + drift[:, None] * jnp.arange(T)[None, :, None] \
        + 0.3 * jax.random.normal(k[16], (B, T, n_s))                     # (B, T, n)
    larg = jax.random.uniform(k[17], (B, 1, n_s, 1), minval=0.4, maxval=1.2)
    prof = jnp.exp(-((jnp.arange(W) - ct[..., None]) / larg) ** 2)         # (B, T, n, W)
    u = jax.random.uniform(k[18], (5, B, n_s))
    signe = jnp.where(u[0] < 0.7, 1.0, -1.0)
    amp = signe * (0.1 + 0.3 * u[1]) * (u[2] < p_scratch)                  # (B, n)
    vis = jax.random.uniform(k[19], (B, T, n_s)) < 0.9                     # disparaît parfois
    entiere = u[3] < 0.5                                                   # moitié : toute la hauteur
    h0 = jnp.where(entiere, -5.0, u[3] * H)
    h1 = jnp.where(entiere, H + 5.0, h0 + (0.3 + 0.7 * u[4]) * H)
    hh = jnp.arange(H)
    vert = jax.nn.sigmoid(hh - h0[..., None]) * jax.nn.sigmoid(h1[..., None] - hh)  # (B, n, H)
    ray = jnp.einsum("btn,bnh,btnw->bthw", amp[:, None] * vis, vert, prof)
    y = y + ray[..., None]

    # 8. tremblement (gate weave) : trajectoire lisse dans le temps (AR(1)), sous-pixel
    rho = 0.7
    eps = jax.random.normal(k[20], (T, B, 2))
    def pas(o, e):
        o = rho * o + math.sqrt(1 - rho ** 2) * e
        return o, o
    _, traj = jax.lax.scan(pas, eps[0], eps[1:])
    traj = jnp.concatenate([eps[:1], traj]).transpose(1, 0, 2)            # (B, T, 2)
    sh = jnp.clip(0.5 * max_shift * traj, -max_shift, max_shift)
    if recentrer:
        sh = sh - sh[:, T // 2:T // 2 + 1]
    y = jax.vmap(jax.vmap(_translater))(y, sh)

    # 9. vignettage / éclairage non uniforme de l'optique, fixe sur la séquence
    cy, cx = 0.2 * (jax.random.uniform(k[21], (2, B, 1, 1, 1, 1)) - 0.5)
    r2 = ((yy - cy) ** 2 + (xx - cx) ** 2) / 0.5                           # 1 dans les coins
    y = y * (1 - vignette * seq(22)[:, None, None, None, None] * r2)

    y = jnp.clip(y, 0, 1)
    return (y, sh) if renvoyer_decalages else y
