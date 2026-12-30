import os
import jax, jax.numpy as jnp
from degrade_film import degrade_film
from defauts_reels import ajouter_defauts_reels

DOSSIER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "videos_synthetiques")


# --- 1. Découpage par séquence (§3.4) -----------------------------------------
def charger_et_decouper(key, chemin=os.path.join(DOSSIER, "clean.npy"), p_train=0.8, p_val=0.1):
    """Charge clean.npy (N, T, H, W, 1) et sépare par SÉQUENCE entière : jamais par image."""
    clean = jnp.load(chemin)
    N = clean.shape[0]
    perm = jax.random.permutation(key, N)            # mélange des séquences, pas des images
    n_train = int(p_train * N)
    n_val = max(1, int(p_val * N))
    train = clean[perm[:n_train]]
    val = clean[perm[n_train:n_train + n_val]]
    test = clean[perm[n_train + n_val:]]
    return train, val, test


# --- 2. Chargeur de patchs (B, T, 64, 64, 1) avec augmentations (§3.2) --------
def _augmenter(key, x):
    """x : une fenêtre (T, H, W, C). Tire au hasard une des 8 symétries du carré
    (transposition + retournements = rotations de 90° et miroirs) et le sens du temps."""
    k = jax.random.bernoulli(key, 0.5, (4,))         # défini 4 bool pour savoir quels transformation appliquées
    x = jnp.where(k[0], x.transpose(0, 2, 1, 3), x)  # transposition H <-> W (patchs carrés)
    x = jnp.where(k[1], x[:, ::-1], x)               # retournement vertical
    x = jnp.where(k[2], x[:, :, ::-1], x)            # retournement horizontal
    x = jnp.where(k[3], x[::-1], x)                  # inversion du sens du temps
    return x


def get_batch(key, data, B=16, T=5, P=64, augment=True):
    """Tire B fenêtres de T images consécutives et de taille P×P dans data (N, Tv, H, W, C).
    Renvoie un lot propre (B, T, P, P, C), de forme fixe pour éviter les recompilations de jit."""
    N, Tv, H, W, C = data.shape
    k_seq, k_t, k_y, k_x, k_aug = jax.random.split(key, 5) 
    seq = jax.random.randint(k_seq, (B,), 0, N)          # quelle séquence
    t0 = jax.random.randint(k_t, (B,), 0, Tv - T + 1)    # première image de la fenêtre
    y0 = jax.random.randint(k_y, (B,), 0, H - P + 1)     # coin du patch (0 si H = P)
    x0 = jax.random.randint(k_x, (B,), 0, W - P + 1)

    def extraire(s, t, y, x):
        return jax.lax.dynamic_slice(data[s], (t, y, x, 0), (T, P, P, C))  # Sortie de l'extrait découpéPo

    lot = jax.vmap(extraire)(seq, t0, y0, x0)            # (B, T, P, P, C)
    if augment:
        lot = jax.vmap(_augmenter)(jax.random.split(k_aug, B), lot)
    return lot


# --- 3. Vieillissement à la volée, intensités tirées au hasard (§3.3) ---------
def random_film(key, x, recentrer=True):
    """Applique degrade_film avec des paramètres différents à chaque appel (chaque lot),
    pour que le modèle voie des films plus ou moins abîmés. Par défaut, le tremblement est relatif
    à l'image centrale : c'est elle que le modèle doit restaurer, à la position où elle se trouve."""
    k = jax.random.split(key, 9)
    u = lambda i, lo, hi: jax.random.uniform(k[i], minval=lo, maxval=hi)
    return degrade_film(k[0], x,
                        p_dust=u(1, 0.0, 1e-3),
                        dust_size=u(2, 0.7, 2.5),
                        p_hair=u(3, 0.0, 0.1),
                        grain=u(4, 0.0, 0.1),
                        flicker=u(5, 0.0, 0.15),
                        p_scratch=u(6, 0.0, 0.7),
                        max_shift=u(7, 0.0, 2.0),
                        blur=u(8, 0.0, 1.2),
                        recentrer=recentrer)


P_INTACTE = 0.10      # part des séquences laissées intactes
P_LEGERE = 0.20       # part des séquences peu abîmées


def random_film_mixte(key, x, p_intacte=P_INTACTE, p_legere=P_LEGERE, realiste=False):
    """Comme random_film, avec des séquences intactes ou peu abîmées, pour que le modèle apprenne
    à ne pas toucher ce qui va bien. Intensités tirées par séquence (et non par lot) :
    - intacte : aucun défaut, entrée = cible ;
    - peu abîmée : chaque défaut n'est gardé qu'avec une probabilité 0,4, et tous sont atténués
      d'un même facteur tiré dans [0,2 ; 1] ;
    - les autres : mêmes plages que random_film.
    realiste (booléen Python) : ajoute les défauts de defauts_reels.py (gros grain, plaques,
    traînées, compression), et ne garde le grain fin de degrade_film qu'une fois sur deux.
    Pour l'apprentissage seulement : validation et test gardent random_film."""
    def une(cle, seq):
        k = jax.random.split(cle, 13)
        u = lambda i, lo, hi: jax.random.uniform(k[i], minval=lo, maxval=hi)
        tirage = u(9, 0.0, 1.0)
        garde = jax.random.bernoulli(k[10], 0.4, (7,)) * u(11, 0.2, 1.0)
        # un facteur par défaut : saleté, grain, scintillement, rayures, tremblement, flou, vignettage
        f = jnp.where(tirage < p_intacte, 0.0, jnp.where(tirage < p_intacte + p_legere, garde, 1.0))
        if realiste:
            kr = jax.random.split(jax.random.fold_in(cle, 99), 3)
            f = f.at[1].multiply(jax.random.bernoulli(kr[0], 0.5))
        y = degrade_film(k[0], seq[None],
                         p_dust=f[0] * u(1, 0.0, 1e-3),
                         dust_size=u(2, 0.7, 2.5),
                         p_hair=f[0] * u(3, 0.0, 0.1),
                         grain=f[1] * u(4, 0.0, 0.1),
                         flicker=f[2] * u(5, 0.0, 0.15),
                         p_scratch=f[3] * u(6, 0.0, 0.7),
                         max_shift=f[4] * u(7, 0.0, 2.0),
                         blur=f[5] * u(8, 0.0, 1.2),
                         vignette=f[6] * 0.2,           # 0,2 : valeur par défaut de degrade_film
                         recentrer=True)[0]
        if realiste:
            poids = jnp.where(tirage < p_intacte, 0.0, jnp.where(
                tirage < p_intacte + p_legere, jax.random.uniform(kr[1], minval=0.1, maxval=0.5), 1.0))
            y = ajouter_defauts_reels(kr[2], y, poids)
        return y
    return jax.vmap(une)(jax.random.split(key, len(x)), x)


# --- Vérification rapide ------------------------------------------------------
if __name__ == "__main__":
    import numpy as np
    import imageio.v3 as iio

    key = jax.random.PRNGKey(0)
    k_split, k_batch, k_film = jax.random.split(key, 3)

    train, val, test = charger_et_decouper(k_split)
    print("train", train.shape, "| val", val.shape, "| test", test.shape)

    propre = jax.jit(get_batch, static_argnames=("B", "T", "P", "augment"))(k_batch, train)
    vieilli = jax.jit(random_film)(k_film, propre)
    print("lot propre", propre.shape, "| lot vieilli", vieilli.shape,
          "| min/max vieilli", float(vieilli.min()), float(vieilli.max()))

    # GIF de contrôle : à gauche la fenêtre propre, à droite la même vieillie
    cote = jnp.concatenate([propre[0], vieilli[0]], axis=2)[..., 0]   # (T, 64, 128)
    u8 = (np.clip(np.asarray(cote), 0, 1) * 255).astype(np.uint8)
    u8 = u8.repeat(4, axis=1).repeat(4, axis=2)
    chemin = os.path.join(DOSSIER, "controle_propre_vs_vieilli.gif")
    iio.imwrite(chemin, u8, duration=200, loop=0)
    print("GIF de contrôle :", chemin)
