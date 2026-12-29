"""Références sans apprentissage (niveau 0) et protocole d'évaluation (étape 6).

Jeu de test fixe : toutes les fenêtres de T images des séquences de test, vieillies avec une
graine fixe. Scores PSNR / SSIM sur l'image centrale, par type de défaut puis tous défauts.
Les hyperparamètres des références (sigma du filtre, nombre de composantes de l'ACP) sont
choisis sur la VALIDATION, jamais sur le test.
"""
import os, time, json
import jax, jax.numpy as jnp
from degrade_film import degrade_film
from donnees import charger_et_decouper, random_film, DOSSIER
from metriques import psnr, ssim

T = 5                       # longueur de la fenêtre (image centrale = T // 2)
P_ACP = 8                   # taille des patchs de l'ACP


# --- Jeu d'évaluation fixe ----------------------------------------------------
def fenetres(data, T=T):
    """Toutes les fenêtres de T images consécutives : (N, Tv, H, W, C) -> (N·(Tv-T+1), T, H, W, C)."""
    N, Tv = data.shape[:2]
    return jnp.concatenate([data[:, t:t + T] for t in range(Tv - T + 1)])


# Défauts isolés : tous les paramètres à 0 sauf ceux du défaut étudié
NEUTRE = dict(p_dust=0.0, p_hair=0.0, grain=0.0, flicker=0.0, vignette=0.0,
              p_scratch=0.0, max_shift=0.0, blur=0.0, fade=0.0, cast=0.0)
SCENARIOS = {
    "Poussières":    dict(p_dust=1e-3, dust_size=1.5, p_hair=0.1),
    "Grain":         dict(grain=0.08),
    "Scintillement": dict(flicker=0.12),
    "Rayures":       dict(p_scratch=1.0),
    "Tremblement":   dict(max_shift=2.0),
    "Flou":          dict(blur=1.2),
    "Tous défauts":  None,                      # random_film : intensités tirées au hasard
}


def vieillir(key, propre, scenario, lot=32):
    """Vieillit le jeu par mini-lots (un tirage de paramètres par lot pour 'Tous défauts').
    Le tremblement est relatif à l'image centrale : dans le scénario 'Tremblement', elle est donc
    déjà correcte, et le score mesure seulement si la méthode l'abîme. La correction du
    tremblement lui-même se mesure à part, avec stabiliser.py."""
    params = SCENARIOS[scenario]
    f = jax.jit(random_film) if params is None else \
        jax.jit(lambda k, x: degrade_film(k, x, recentrer=True, **{**NEUTRE, **params}))
    keys = jax.random.split(key, -(-len(propre) // lot))
    return jnp.concatenate([f(k, propre[i * lot:(i + 1) * lot]) for i, k in enumerate(keys)])


# --- Référence 1 : filtre gaussien sur l'image centrale ----------------------
def filtre_gaussien(x, sigma):
    """x : (B, T, H, W, C) vieilli -> image centrale lissée (B, H, W, C), bords répliqués."""
    img = x[:, x.shape[1] // 2]
    r = max(1, int(3 * sigma + 0.5))
    t = jnp.arange(-r, r + 1)
    g = jnp.exp(-0.5 * (t / sigma) ** 2); g = g / g.sum()
    H, W = img.shape[1:3]
    p = jnp.pad(img, ((0, 0), (r, r), (0, 0), (0, 0)), mode="edge")
    img = sum(g[i] * p[:, i:i + H] for i in range(2 * r + 1))
    p = jnp.pad(img, ((0, 0), (0, 0), (r, r), (0, 0)), mode="edge")
    return sum(g[i] * p[:, :, i:i + W] for i in range(2 * r + 1))


# --- Référence 2 : médiane temporelle ----------------------------------------
def mediane_temporelle(x):
    """Médiane pixel par pixel sur les T images de la fenêtre : (B, T, H, W, C) -> (B, H, W, C)."""
    return jnp.median(x, axis=1)


# --- Référence 3 : ACP de patchs (Ex. 2.6 : autoencodeur linéaire = ACP) -----
def _extraire_patchs(img, P=P_ACP):
    """img (B, H, W) -> tous les patchs P×P qui se recouvrent (pas de 1) : (B, H-P+1, W-P+1, P·P)."""
    B, H, W = img.shape
    h, w = H - P + 1, W - P + 1
    return jnp.stack([img[:, dy:dy + h, dx:dx + w] for dy in range(P) for dx in range(P)], -1)


def _recoller(patchs, H, W, P=P_ACP):
    """Inverse de _extraire_patchs : moyenne des estimations qui se recouvrent en chaque pixel."""
    B, h, w, _ = patchs.shape
    somme = jnp.zeros((B, H, W)); compte = jnp.zeros((1, H, W))
    for i, (dy, dx) in enumerate((dy, dx) for dy in range(P) for dx in range(P)):
        somme = somme.at[:, dy:dy + h, dx:dx + w].add(patchs[..., i])
        compte = compte.at[:, dy:dy + h, dx:dx + w].add(1.0)
    return somme / compte


def ajuster_acp(key, train, n_max=200_000):
    """ACP des patchs 8×8 d'images PROPRES d'apprentissage. Renvoie (moyenne, composantes V)."""
    imgs = train.reshape(-1, *train.shape[2:])[..., 0]                    # toutes les images
    pt = _extraire_patchs(imgs).reshape(-1, P_ACP * P_ACP)
    pt = pt[jax.random.choice(key, len(pt), (min(n_max, len(pt)),), replace=False)]
    mu = pt.mean(0)
    _, s, Vt = jnp.linalg.svd(pt - mu, full_matrices=False)               # Ex. 1.3 : SVD
    return mu, Vt, s


def acp_patchs(x, mu, Vt, k):
    """Projette chaque patch de l'image centrale vieillie sur les k premières composantes,
    reconstruit, puis recolle en moyennant les recouvrements."""
    img = x[:, x.shape[1] // 2, ..., 0]
    B, H, W = img.shape
    pt = _extraire_patchs(img) - mu
    V = Vt[:k]
    rec = (pt @ V.T) @ V + mu                                             # encodeur puis décodeur linéaires
    return _recoller(rec, H, W)[..., None]


# --- Évaluation ---------------------------------------------------------------
PSNR_MAX = 50.0   # plafond par image : une image quasi intacte (MSE ~ 0) donnerait ~120 dB
                  # et dominerait la moyenne (cas du flou, dont le sigma est tiré dans [0, blur])


def evaluer(methode, vieilli, propre, lot=64):
    """PSNR (plafonné à PSNR_MAX) et SSIM moyens sur l'image centrale, et temps moyen par image (ms)."""
    cible = propre[:, propre.shape[1] // 2]
    methode(vieilli[:lot]).block_until_ready()                            # compilation hors chrono
    t0 = time.perf_counter()
    sortie = jnp.concatenate([methode(vieilli[i:i + lot]) for i in range(0, len(vieilli), lot)])
    sortie.block_until_ready()
    ms = 1000 * (time.perf_counter() - t0) / len(vieilli)
    sortie = jnp.clip(sortie, 0, 1)
    p = jnp.minimum(psnr(sortie, cible), PSNR_MAX)
    return float(p.mean()), float(ssim(sortie, cible).mean()), ms


if __name__ == "__main__":
    key = jax.random.PRNGKey(0)
    k_split, k_acp, k_val, k_test = jax.random.split(key, 4)
    train, val, test = charger_et_decouper(k_split)                       # même découpage que donnees.py
    val_p, test_p = fenetres(val), fenetres(test)
    print(f"fenêtres : validation {val_p.shape}, test {test_p.shape}")

    # Choix des hyperparamètres sur la validation, défauts 'Tous défauts'
    val_v = vieillir(k_val, val_p, "Tous défauts")
    sigmas = [0.5, 0.75, 1.0, 1.5, 2.0]
    sc = {s: evaluer(jax.jit(lambda x, s=s: filtre_gaussien(x, s)), val_v, val_p)[0] for s in sigmas}
    sigma = max(sc, key=sc.get)
    print("validation, filtre gaussien :", {s: round(v, 2) for s, v in sc.items()}, "-> sigma =", sigma)

    mu, Vt, s = ajuster_acp(k_acp, train)
    ks = [2, 4, 8, 12, 16, 24, 32]
    sc = {k: evaluer(jax.jit(lambda x, k=k: acp_patchs(x, mu, Vt, k)), val_v, val_p)[0] for k in ks}
    k_acp_opt = max(sc, key=sc.get)
    print("validation, ACP :", {k: round(v, 2) for k, v in sc.items()}, "-> k =", k_acp_opt)

    methodes = {
        "Entrée vieillie":     jax.jit(lambda x: x[:, x.shape[1] // 2]),
        f"Filtre gaussien (σ={sigma})": jax.jit(lambda x: filtre_gaussien(x, sigma)),
        f"Médiane temporelle ({T} images)": jax.jit(mediane_temporelle),
        f"ACP de patchs 8×8 (k={k_acp_opt})": jax.jit(lambda x: acp_patchs(x, mu, Vt, k_acp_opt)),
    }

    # Scores sur le test, défaut par défaut
    res = {m: {} for m in methodes}
    for i, sc_nom in enumerate(SCENARIOS):
        vieilli = vieillir(jax.random.fold_in(k_test, i), test_p, sc_nom)
        for m, f in methodes.items():
            res[m][sc_nom] = evaluer(f, vieilli, test_p)
        print(f"  {sc_nom} : fait")

    # Tableaux PSNR et SSIM au format Markdown (à recopier dans le rapport)
    noms = list(SCENARIOS)
    lignes = []
    for titre, j, fmt in [("PSNR (dB)", 0, "{:.2f}"), ("SSIM", 1, "{:.3f}")]:
        lignes += [f"\n**{titre}** — test, image centrale, fenêtre de {T} images\n",
                   "| Méthode | " + " | ".join(noms) + " | Temps / image (ms) |",
                   "| --- |" + " --- |" * (len(noms) + 1)]
        for m in methodes:
            ms = res[m]["Tous défauts"][2]
            lignes.append(f"| {m} | " + " | ".join(fmt.format(res[m][n][j]) for n in noms)
                          + f" | {ms:.3f} |")
    tableau = "\n".join(lignes)
    print(tableau)

    chemin = os.path.join(DOSSIER, "resultats_references.md")
    with open(chemin, "w") as f:
        f.write(tableau + "\n")
    with open(chemin.replace(".md", ".json"), "w") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)

    # Figure : vieilli / références / propre sur quelques exemples 'Tous défauts'
    import numpy as np
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    vieilli = vieillir(jax.random.fold_in(k_test, len(SCENARIOS) - 1), test_p, "Tous défauts")
    idx = [0, 60, 120, 180]
    cols = list(methodes) + ["Propre"]
    fig, ax = plt.subplots(len(idx), len(cols), figsize=(2.4 * len(cols), 2.4 * len(idx)))
    for r, i in enumerate(idx):
        sorties = [methodes[m](vieilli[i:i + 1])[0] for m in methodes] + [test_p[i, T // 2]]
        for c, (nom, im) in enumerate(zip(cols, sorties)):
            ax[r, c].imshow(np.clip(np.asarray(im[..., 0]), 0, 1), cmap="gray", vmin=0, vmax=1)
            ax[r, c].set_xticks([]); ax[r, c].set_yticks([])
            if c < len(methodes):
                ax[r, c].set_xlabel(f"{float(psnr(jnp.clip(im, 0, 1), test_p[i, T // 2])):.1f} dB", fontsize=8)
            if r == 0:
                ax[r, c].set_title(nom.split(" (")[0], fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(DOSSIER, "references_exemples.png"), dpi=120)
    print("résultats :", chemin, "| figure :", os.path.join(DOSSIER, "references_exemples.png"))
