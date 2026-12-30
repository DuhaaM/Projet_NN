"""Filtre temporel : nettoie chaque image à l'aide de ses voisines, après le réseau.

1. les 8 images les plus proches du même plan sont recalées sur l'image courante ;
2. une petite tache présente sur cette seule image (poussière) est remplacée par leur médiane ;
3. le grain est moyenné avec les voisines, là où elles ressemblent à l'image.
Une voisine de luminosité ou de contraste trop différents (fondu, éclair) n'est pas utilisée : elle
ferait apparaître des formes absentes de l'image. Les grandes différences sont des objets en mouvement : elles, et leurs alentours, ne sont pas
retouchées. Les rayures fixes, présentes sur toutes les images, ne sont pas corrigées.
"""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import jax, jax.numpy as jnp
from scipy import ndimage as nd
from modele import _boite, _lire, deplacements
from stabiliser import SEUIL_COUPE, _correlation

VOISINES = 8
AIRE_MAX = 8.5e-4     # plus grande saleté, en fraction de l'image (au-delà : mouvement)
MARGE = 0.03          # zone protégée autour d'un mouvement, en fraction du petit côté
VOISINES_MIN = 3      # en dessous, l'image n'est pas filtrée
ECART_LUM = 0.03      # écart maximal de luminosité moyenne avec une voisine
RAPPORT_CONTRASTE = 1.2   # rapport maximal des écarts-types
PART_MAX = 0.2        # surface maximale qui diffère encore d'une voisine recalée
BRUIT_MIN = 1.5 / 255 # évite de prendre pour des saletés les détails d'une image très propre


@jax.jit
def _deplacements(y, vo):
    ref = jnp.repeat(y[None], len(vo), 0)
    vo = vo - vo.mean((1, 2), keepdims=True) + y.mean()
    return (vo, *deplacements(ref, vo))


@jax.jit
def _comparer(y, vo, dy, dx):
    """Voisines déformées et mises à la luminosité locale de y, puis écarts à leur médiane."""
    vo = _lire(vo, dy, dx)
    b = _boite(_boite(vo - y, 12), 12)
    vo = vo - b * (jnp.abs(b) < 0.06)
    med = jnp.median(vo, 0)
    # Mesuré avec la voisine la plus proche : un grand changement ne doit pas passer pour du bruit
    seul = 0.78 * 1.4826 * jnp.median(jnp.abs(vo - y).reshape(len(vo), -1), 1).min()
    bruit = jnp.maximum(jnp.minimum(1.4826 * jnp.median(jnp.abs(y - med)), seul), BRUIT_MIN)
    accord = _boite(jnp.median(jnp.abs(vo - med), 0)[None], 1)[0]
    ecart = jnp.maximum(jnp.abs(_boite((y - med)[None], 1)[0]), 0.6 * jnp.abs(y - med))
    part = (_boite(jnp.abs(vo - y), 2) > 6 / 255).mean((1, 2))
    return vo, med, bruit, accord, ecart, part


@jax.jit
def _moyenner(vo, y, bruit):
    d = _boite((vo - y) ** 2, 2)
    w = jnp.exp(-jnp.maximum(d - 2 * bruit ** 2, 0) / bruit ** 2)
    return (y + (w * vo).sum(0)) / (1 + w.sum(0))


def trouver_saletes(ecart, accord, bruit):
    """Masque des petites taches isolées : chacune est acceptée ou refusée en entier."""
    H, W = ecart.shape
    ferme = nd.binary_closing(np.pad(ecart > 3 * bruit, 3), np.ones((3, 3)), iterations=2)[3:-3, 3:-3]
    lab, n = nd.label(ferme)
    if n == 0:
        return np.zeros((H, W), bool)
    gros = np.bincount(lab.ravel()) > AIRE_MAX * H * W
    gros[0] = False
    refus = accord > 1.5 * bruit                           # voisines en désaccord entre elles
    if gros.any():
        refus |= nd.binary_dilation(gros[lab], iterations=max(1, round(MARGE * min(H, W))))
    garde = ~gros
    garde[np.unique(lab[refus])] = False
    garde[0] = False
    return garde[lab]


def nettoyer(y, voisines):
    """y (H, W), voisines (N, H, W), dans [0, 1] -> (image nettoyée, masque des saletés)."""
    y = np.asarray(y, np.float32)
    vo, dy, dx = _deplacements(y, np.asarray(voisines, np.float32))
    v, med, bruit, accord, ecart, part = _comparer(y, vo, dy, dx)
    bonnes = np.flatnonzero(np.asarray(part) <= PART_MAX)
    if len({np.asarray(voisines[i]).tobytes() for i in bonnes}) < VOISINES_MIN:
        return y, np.zeros(y.shape, bool)                  # image sans équivalent (éclair, explosion)
    if len(bonnes) < len(vo):
        i = np.resize(bonnes, len(vo))                     # taille fixe : pas de recompilation
        vo, dy, dx = vo[i], dy[i], dx[i]
        v, med, bruit, accord, ecart, _ = _comparer(y, vo, dy, dx)
    m = trouver_saletes(np.asarray(ecart), np.asarray(accord), float(bruit))
    if m.any():
        # La saleté fausse le recalage autour d'elle : on y reprend le déplacement des pixels sains
        autour = nd.binary_dilation(m, iterations=8)
        if not autour.all():
            i, j = nd.distance_transform_edt(autour, return_distances=False, return_indices=True)
            v, med, *_ = _comparer(y, vo, np.asarray(dy)[:, i, j], np.asarray(dx)[:, i, j])
        poids = np.clip(nd.gaussian_filter(nd.binary_dilation(m, iterations=3).astype(np.float32), 1) , 0, 1)
        poids[nd.binary_dilation(m, iterations=1)] = 1     # bords fondus, tache entièrement couverte
        y = y + poids * (np.asarray(med) - y)
    return np.asarray(_moyenner(v, y, bruit)), m


def compatibles(a, b):
    """a, b : (luminosité moyenne, écart-type) de deux images."""
    return abs(a[0] - b[0]) < ECART_LUM and \
        max(a[1], b[1]) < RAPPORT_CONTRASTE * min(a[1], b[1]) + 2 / 255


def filtrer(elements, fils=4):
    """elements : (image (H, W), infos), dans l'ordre -> (image nettoyée, infos), dans l'ordre.
    Seules quelques images restent en mémoire ; `fils` images sont calculées à la fois."""
    def fenetres():
        tampon, plan, prochain = {}, 0, 0                  # numéro -> (image, infos, plan, stats)

        def fenetre(c):
            y, infos, p, s = tampon[c]
            proches = sorted((i for i in tampon if i != c and tampon[i][2] == p
                              and compatibles(s, tampon[i][3])), key=lambda i: abs(i - c))
            return y, [tampon[i][0] for i in proches[:VOISINES]], infos

        n = 0
        for y, infos in elements:
            if n and _correlation(tampon[n - 1][0], y) < SEUIL_COUPE:
                plan += 1
            tampon[n] = (y, infos, plan, (float(y.mean()), float(y.std())))
            n += 1
            while prochain + VOISINES < n:
                yield fenetre(prochain)
                prochain += 1
                tampon.pop(prochain - 1 - VOISINES, None)
        for c in range(prochain, n):
            yield fenetre(c)

    def une(y, vo, infos):
        if len(vo) < VOISINES_MIN:                         # plan très court, fondu ou éclair
            return y, infos
        vo = [vo[i % len(vo)] for i in range(VOISINES)]    # taille fixe : pas de recompilation
        return nettoyer(y, np.stack(vo))[0], infos

    with ThreadPoolExecutor(fils) as pool:
        attente = deque()
        for f in fenetres():
            attente.append(pool.submit(une, *f))
            if len(attente) >= 2 * fils:
                yield attente.popleft().result()
        while attente:
            yield attente.popleft().result()
