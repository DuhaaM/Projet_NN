"""Stabilisation d'une vidéo : corrige le tremblement global (translations), avant le réseau.

    python stabiliser.py        # évaluation sur DAVIS vieilli, où les vrais décalages sont connus

1. translation entre images successives, par corrélation de phase ;  2. cumul : trajectoire ;
3. lissage, pour garder les mouvements de caméra ;  4. correction de l'écart à la trajectoire lissée.
Chaque plan est traité séparément. Rotations et déformations de la pellicule ne sont pas corrigées.
"""
import numpy as np
from scipy.ndimage import gaussian_filter, median_filter, shift
from skimage.registration import phase_cross_correlation

FLOU = 1.5            # flou avant estimation : atténue grain et petites poussières
SIGMA = 8.0           # lissage de la trajectoire, en images
SEUIL_COUPE = 0.3     # corrélation entre images successives sous laquelle on change de plan
TOLERANCE = 0.025     # écart maximal au mouvement des images voisines, en fraction du petit côté
MAX_CORR = 0.05       # correction maximale, en fraction de la hauteur / largeur


def _preparer(gris):
    """Copie floutée, sans les basses fréquences (scintillement, vignettage) ni les bords."""
    g = gaussian_filter(gris, FLOU) - gaussian_filter(gris, 8 * FLOU)
    H, W = g.shape
    return g * np.hanning(H)[:, None] * np.hanning(W)[None]


def _correlation(a, b):
    a, b = (gaussian_filter(i, 3) for i in (a, b))
    a, b = a - a.mean(), b - b.mean()
    n = np.sqrt((a ** 2).sum() * (b ** 2).sum())
    return (a * b).sum() / n if n > 1e-8 else 1.0


def _translation(a, b, centre=None, rayon=None):
    """Déplacement (dy, dx) de b par rapport à a. Avec centre et rayon, la recherche est limitée
    à centre ± rayon pixels (pic de corrélation affiné par une parabole)."""
    if not a.any() or not b.any():                         # image unie : rien à mesurer
        return np.zeros(2)
    if centre is None:
        return -phase_cross_correlation(a, b, upsample_factor=20, normalization=None)[0]
    H, W = a.shape
    c = np.fft.ifft2(np.fft.fft2(b) * np.conj(np.fft.fft2(a))).real
    dy, dx = np.fft.fftfreq(H, 1 / H)[:, None], np.fft.fftfreq(W, 1 / W)[None]
    ok = (abs(dy - centre[0]) <= rayon) & (abs(dx - centre[1]) <= rayon)
    i, j = np.unravel_index(np.argmax(np.where(ok, c, -np.inf)), c.shape)

    def sommet(m, o, p):
        q = m - 2 * o + p
        return float(np.clip(0.5 * (m - p) / q, -0.5, 0.5)) if q < 0 else 0.0
    return np.array([dy[i, 0] + sommet(c[i - 1, j], c[i, j], c[(i + 1) % H, j]),
                     dx[0, j] + sommet(c[i, j - 1], c[i, j], c[i, (j + 1) % W])])


def estimer(gris):
    """gris : liste d'images (H, W). -> (trajectoire (N, 2) en (dy, dx), débuts de plan).
    La trajectoire repart de 0 à chaque plan."""
    N, prets = len(gris), [_preparer(g) for g in gris]
    coupes = [0] + [i for i in range(1, N) if _correlation(gris[i - 1], gris[i]) < SEUIL_COUPE]
    rayon = max(3.0, TOLERANCE * min(gris[0].shape))
    traj = np.zeros((N, 2))
    for a, b in zip(coupes, coupes[1:] + [N]):
        if b - a < 2:
            continue
        d = np.array([_translation(prets[i - 1], prets[i]) for i in range(a + 1, b)])
        # Saut très différent de ses voisins : la corrélation a suivi un objet, pas le décor
        med = median_filter(d, size=(5, 1), mode="nearest")
        for i in np.flatnonzero((abs(d - med) > rayon).any(1)):
            d[i] = _translation(prets[a + i], prets[a + i + 1], med[i], rayon)
        traj[a + 1:b] = np.cumsum(d, axis=0)
    return traj, coupes


def lisser(c, sigma):
    """Régression linéaire locale à poids gaussiens : un panoramique régulier est conservé tel
    quel, y compris au début et à la fin du plan."""
    n = len(c)
    if n < 3:
        return c.copy()
    u = np.arange(n)[None] - np.arange(n)[:, None]
    w = np.exp(-0.5 * (u / sigma) ** 2)
    s0, s1, s2 = w.sum(1), (w * u).sum(1), (w * u * u).sum(1)
    return ((s2[:, None] * w - s1[:, None] * w * u) / (s0 * s2 - s1 ** 2)[:, None]) @ c


def corrections(traj, coupes, forme, sigma=SIGMA):
    """Translation (dy, dx) à appliquer à chaque image, bornée à MAX_CORR."""
    c = np.zeros_like(traj)
    for a, b in zip(coupes, coupes[1:] + [len(traj)]):
        c[a:b] = lisser(traj[a:b], sigma) - traj[a:b]
    m = MAX_CORR * np.array(forme[:2])
    return np.clip(c, -m, m)


def deplacer(im, d):
    """Translation sous-pixel (cubique) de im (H, W) ou (H, W, C), bords répliqués."""
    d = tuple(d) + (0,) * (im.ndim - 2)
    return np.clip(shift(im, d, order=3, mode="nearest"), 0, 1).astype(np.float32)


def stabiliser(images, gris=None, sigma=SIGMA):
    """images : liste (H, W) ou (H, W, 3) dans [0, 1] ; gris : leurs luminances si en couleur.
    -> (images stabilisées une par une, corrections (N, 2), débuts de plan)."""
    traj, coupes = estimer(images if gris is None else gris)
    corr = corrections(traj, coupes, images[0].shape, sigma)
    return (deplacer(im, d) for im, d in zip(images, corr)), corr, coupes


# --- Évaluation ---------------------------------------------------------------
def _mesurer(e):
    """Un cas (vidéo propre, vieillie, vrais décalages) -> erreurs et à-coups pour chaque sigma."""
    propre, vieilli, sh = e
    ref, _ = estimer(list(propre))                         # mouvement réel de la caméra
    traj, coupes = estimer(list(vieilli))
    err = np.diff(traj - ref - sh, axis=0)
    acc = lambda t: np.diff(t, n=2, axis=0)                # à-coups : dérivée seconde
    return err, len(coupes) - 1, acc(ref), acc(ref + sh), \
        {s: acc(ref + sh + corrections(traj, coupes, propre.shape[1:], s)) for s in (2.0, 4.0, 8.0)}


def evaluer_stabilisation(graine=0):
    """Vidéos DAVIS de test, tremblement fort (max_shift = 2) et autres défauts par défaut.
    « fixe » : une image répétée, donc sans mouvement réel ; « réelle » : la vidéo elle-même."""
    import os
    from multiprocessing import get_context
    import jax, jax.numpy as jnp
    from degrade_film import degrade_film
    from entrainement import charger_donnees
    test = charger_donnees("davis")[2]
    vieillir = jax.jit(lambda k, x: degrade_film(k, x, max_shift=2.0, renvoyer_decalages=True))
    cas = []
    for mode in ("fixe", "réelle"):
        for i, v in enumerate(test):
            v = jnp.repeat(v[:1], len(v), 0) if mode == "fixe" else v
            y, sh = vieillir(jax.random.fold_in(jax.random.PRNGKey(graine), i), v[None])
            cas.append((np.asarray(v[..., 0]), np.asarray(y[0, ..., 0]), np.asarray(sh[0])))
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):  # un seul fil par processus
        os.environ[v] = "1"
    with get_context("spawn").Pool(max(1, min(8, (os.cpu_count() or 2) - 2))) as p:
        res = p.map(_mesurer, cas, chunksize=1)
    rms = lambda l: float(np.sqrt(np.mean(np.square(np.concatenate(l)))))
    for j, mode in enumerate(("fixe", "réelle")):
        r = res[j * len(test):(j + 1) * len(test)]
        e = np.abs(np.concatenate([x[0] for x in r]))
        print(f"{mode} ({len(r)} vidéos) | fausses coupes {sum(x[1] for x in r)} | erreur par saut : "
              f"médiane {np.median(e):.3f}, RMS {rms([x[0] for x in r]):.3f}, max {e.max():.2f} px")
        print(f"   à-coups RMS (px) : propre {rms([x[2] for x in r]):.2f} | vieillie {rms([x[3] for x in r]):.2f}"
              " | stabilisée " + ", ".join(f"{rms([x[4][s] for x in r]):.2f} (sigma {s:g})" for s in r[0][4]))


if __name__ == "__main__":
    evaluer_stabilisation()
