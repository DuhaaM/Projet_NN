"""Apprentissage du premier modèle (étape 5, semaine 3). À lancer dans cet ordre :

    python entrainement.py surapprentissage        # 1. un seul lot : la perte doit s'effondrer
    python entrainement.py gaussien                # 2. mise au point sur bruit gaussien (5 images)
    python entrainement.py analyse-gaussien        #    PSNR en fonction de sigma, et images
    python entrainement.py film --n-frames 1       # 3. défauts de pellicule, image seule
    python entrainement.py film --n-frames 9       #    défauts de pellicule, 9 images
    python entrainement.py comparer                # 4. tableau par défaut sur le test, et figure

Options : --iters, --lot, --lr, --perte {l1,l2,huber}, --valider-tous-les.
« film » et « comparer » acceptent aussi --donnees davis (vraies vidéos, voir preparer_davis.py) ;
leurs fichiers de sortie portent alors le suffixe _davis, à côté des résultats synthétiques.
Leurs fichiers portent aussi le suffixe _recentre (tremblement relatif à l'image centrale).
Dans resultats_semaine3/ : modèles .npz à la racine, surapprentissage et gaussien dans controles/,
courbes des modèles « film » dans entrainements/, tableaux et figures de « comparer » dans comparaisons/.
"""
import argparse, json, os, time
from functools import partial
import numpy as np
import jax, jax.numpy as jnp
import optax
from flax import nnx
from donnees import charger_et_decouper, get_batch, random_film, random_film_mixte, DOSSIER
from metriques import psnr
from modele import MODELES, StackCNN, nb_parametres, sauver, charger
from references import (SCENARIOS, PSNR_MAX, fenetres, vieillir, evaluer, filtre_gaussien,
                        mediane_temporelle, ajuster_acp, acp_patchs)

SORTIE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "resultats_semaine3")
DAVIS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "davis", "clean_reel.npy")
T_FILM = 9            # fenêtre vieillie donnée à TOUS les modèles 'film', même au CNN 1 image
T_VIDEO = 20          # clean.npy n'a que 10 images par séquence : trop court pour des fenêtres de 9


def chemin_sortie(dossier, fichier):
    """Chemin d'un fichier de résultats dans un sous-dossier de SORTIE, créé au besoin."""
    os.makedirs(os.path.join(SORTIE, dossier), exist_ok=True)
    return os.path.join(SORTIE, dossier, fichier)


# --- Données ------------------------------------------------------------------
def suffixe(args):
    """Distingue les fichiers de sortie. « _recentre » : tremblement relatif à l'image centrale ;
    les fichiers film_* et comparaison* sans ce suffixe datent de l'ancien protocole, non comparable."""
    return ("_recentre" if args.commande in ("film", "comparer") else "") + \
        ("" if args.donnees == "synthetique" else f"_{args.donnees}")


def charger_donnees(donnees="synthetique"):
    """« davis » : vraies vidéos (90, 25, 240, 427, 1), découpées par vidéo entière.
    « synthetique » : séquences de 20 images, créées au premier appel dans clean_T20.npy (clean.npy est intact).
    Mêmes graines que Vidéos.py et même découpage que references.py : les séquences de test
    sont les mêmes, simplement prolongées."""
    cle = jax.random.split(jax.random.PRNGKey(0), 4)[0]
    if donnees == "davis":
        if not os.path.exists(DAVIS):
            raise SystemExit(f"{DAVIS} absent : lancer d'abord « python preparer_davis.py »")
        return charger_et_decouper(cle, DAVIS)
    chemin = os.path.join(DOSSIER, f"clean_T{T_VIDEO}.npy")
    if not os.path.exists(chemin):
        from Vidéos import bouncing_disks
        print("génération de", chemin)
        cles = jax.random.split(jax.random.PRNGKey(0), 512)
        np.save(chemin, np.asarray(jax.jit(jax.vmap(lambda k: bouncing_disks(k, T=T_VIDEO)))(cles)))
    return charger_et_decouper(cle, chemin)


def degrade(key, x, smin=5 / 255, smax=50 / 255):
    """Mise au point : bruit gaussien seul, un sigma par séquence."""
    k1, k2 = jax.random.split(key)
    sigma = jax.random.uniform(k1, (x.shape[0], 1, 1, 1, 1), minval=smin, maxval=smax)
    return x + sigma * jax.random.normal(k2, x.shape)


def jeu_validation(val, T, mode, n=128):
    """Jeu de validation fixe : n fenêtres tirées une fois pour toutes, vieillies une seule fois."""
    k1, k2 = jax.random.split(jax.random.PRNGKey(1))
    f = fenetres(val, T)
    propre = f[jax.random.permutation(k1, len(f))[:n]]
    if mode == "gaussien":
        return degrade(k2, propre), propre
    return vieillir(k2, propre, "Tous défauts", lot=8), propre     # 16 tirages d'intensités


# --- Perte et pas d'apprentissage --------------------------------------------
PERTES = {"l1": jnp.abs, "l2": jnp.square, "huber": lambda e: optax.huber_loss(e, delta=0.05)}


def faire_pas(perte):
    @nnx.jit
    def pas(model, opt, vieilli, propre):
        def cout(m):
            return PERTES[perte](m(vieilli) - propre[:, propre.shape[1] // 2]).mean()
        valeur, grads = nnx.value_and_grad(cout)(model)
        opt.update(model, grads)
        return valeur
    return pas


def faire_optimiseur(model, lr, iters):
    tx = optax.chain(optax.clip_by_global_norm(1.0),
                     optax.adam(optax.cosine_decay_schedule(lr, iters)))
    return nnx.Optimizer(model, tx, wrt=nnx.Param)


@nnx.jit
def predire(model, x):
    return model(x)


def psnr_moyen(sortie, propre):
    """Même convention que references.evaluer : sortie dans [0, 1], plafond par image."""
    p = psnr(jnp.clip(sortie, 0, 1), propre[:, propre.shape[1] // 2])
    return float(jnp.minimum(p, PSNR_MAX).mean())


def psnr_modele(model, vieilli, propre, lot=32):
    return psnr_moyen(jnp.concatenate([predire(model, vieilli[i:i + lot])
                                       for i in range(0, len(vieilli), lot)]), propre)


# --- 1. Surapprentissage d'un seul lot ----------------------------------------
def surapprentissage(args):
    """Même lot propre ET mêmes défauts à chaque itération : la perte doit tendre vers 0."""
    train, _, _ = charger_donnees()
    k1, k2 = jax.random.split(jax.random.PRNGKey(0))
    propre = get_batch(k1, train, B=4, T=T_FILM)
    vieilli = random_film(k2, propre)
    iters = args.iters or 1500
    model = StackCNN(n_frames=args.n_frames or T_FILM, rngs=nnx.Rngs(0))
    opt, pas = faire_optimiseur(model, args.lr, iters), faire_pas(args.perte)
    p0 = psnr_modele(model, vieilli, propre)
    etapes = sorted({iters // 10, iters // 3})             # instantanés intermédiaires
    instantanes, pertes = {}, []
    for i in range(iters):
        v = float(pas(model, opt, vieilli, propre))
        pertes.append(v)
        if i + 1 in etapes:
            instantanes[i + 1] = predire(model, vieilli)
        if i % 100 == 0 or i == iters - 1:
            print(f"itération {i:5d} | perte {v:.5f}", flush=True)
    instantanes[iters] = predire(model, vieilli)
    v0, v = pertes[0], pertes[-1]
    print(f"perte divisée par {v0 / v:.1f} | PSNR {p0:.2f} -> {psnr_modele(model, vieilli, propre):.2f} dB")
    print("OK : le modèle surapprend le lot." if v < 0.1 * v0 else
          "ATTENTION : la perte reste au-dessus de 10 % de sa valeur initiale "
          "(plus d'itérations, ou bug ?).")
    figure_surapprentissage(vieilli, propre, instantanes, pertes)


def figure_surapprentissage(vieilli, propre, instantanes, pertes):
    """Courbe de perte à chaque itération, puis pour chaque image du lot :
    vieillie | restaurée à plusieurs instants | propre | erreur |restaurée − propre| finale."""
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    c = T_FILM // 2
    cible = propre[:, c]

    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.semilogy(pertes, lw=0.6, alpha=0.5, label="perte de chaque itération")
    w = max(1, len(pertes) // 50)
    ax.semilogy(np.arange(w - 1, len(pertes)), np.convolve(pertes, np.ones(w) / w, "valid"),
                label=f"moyenne glissante ({w} it.)")
    ax.set(xlabel="itération", ylabel="perte", title="Surapprentissage d'un seul lot")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(chemin_sortie("controles", "surapprentissage_perte.png"), dpi=120)
    plt.close(fig)

    erreur = [jnp.abs(jnp.clip(instantanes[max(instantanes)], 0, 1) - cible)]
    colonnes = ([("Vieillie (entrée)", vieilli[:, c])]
                + [(f"Restaurée, it. {i}", jnp.clip(s, 0, 1)) for i, s in instantanes.items()]
                + [("Propre (cible)", cible)])
    B = len(cible)
    fig, ax = plt.subplots(B, len(colonnes) + 1, figsize=(2.3 * (len(colonnes) + 1), 2.4 * B))
    for r in range(B):
        for k, (titre, ims) in enumerate(colonnes):
            ax[r, k].imshow(np.asarray(ims[r, ..., 0]), cmap="gray", vmin=0, vmax=1)
            if titre != "Propre (cible)":
                ax[r, k].set_xlabel(f"{float(psnr(ims[r], cible[r])):.1f} dB", fontsize=8)
            if r == 0:
                ax[r, k].set_title(titre, fontsize=9)
        im = ax[r, -1].imshow(np.asarray(erreur[0][r, ..., 0]), cmap="magma", vmin=0, vmax=0.1)
        if r == 0:
            ax[r, -1].set_title("|erreur| finale", fontsize=9)
        fig.colorbar(im, ax=ax[r, -1], fraction=0.046)
        for a in ax[r]:
            a.set_xticks([]); a.set_yticks([])
    fig.tight_layout()
    chemin = chemin_sortie("controles", "surapprentissage_images.png")
    fig.savefig(chemin, dpi=120)
    plt.close(fig)
    print("figures :", chemin, "et surapprentissage_perte.png")


# --- 2 bis. Analyse du modèle gaussien sur le test ---------------------------
def analyse_gaussien(args):
    """PSNR sur le test en fonction du niveau de bruit sigma, y compris au-delà de l'intervalle
    d'apprentissage [5, 50]/255, et exemples bruité / filtre gaussien / CNN / propre."""
    chemin = os.path.join(SORTIE, "gaussien_5img.npz")
    if not os.path.exists(chemin):
        raise SystemExit("modèle absent : lancer d'abord « python entrainement.py gaussien »")
    model = charger(chemin)
    T = model.n_frames
    _, val, test = charger_donnees()
    test_p = fenetres(test, T)
    cible = test_p[:, T // 2]

    # Sigma du filtre gaussien choisi sur la validation, comme pendant l'entraînement
    val_v, val_p = jeu_validation(val, T, "gaussien")
    s_f = max((0.5, 0.75, 1.0, 1.5, 2.0), key=lambda s: psnr_moyen(filtre_gaussien(val_v, s), val_p))
    methodes = {"Entrée bruitée": lambda x: x[:, T // 2],
                f"Filtre gaussien (σ={s_f})": lambda x: filtre_gaussien(x, s_f),
                f"Médiane temporelle ({T} images)": mediane_temporelle,
                f"CNN {T} images": lambda x: jnp.concatenate(
                    [predire(model, x[i:i + 64]) for i in range(0, len(x), 64)])}

    niveaux = [5, 10, 15, 20, 25, 30, 40, 50, 60, 75, 100]               # en /255
    cle = jax.random.PRNGKey(3)
    res, bruites = {m: [] for m in methodes}, {}
    for j, s in enumerate(niveaux):
        bruite = test_p + s / 255 * jax.random.normal(jax.random.fold_in(cle, j), test_p.shape)
        bruites[s] = bruite
        for m, f in methodes.items():
            res[m].append(psnr_moyen(f(bruite), test_p))
        print(f"  σ = {s:3d}/255 : " + " | ".join(f"{m.split(' (')[0]} {res[m][-1]:.2f}" for m in methodes),
              flush=True)

    lignes = [f"\n**PSNR (dB) en fonction de σ** — test ({len(test_p)} fenêtres de {T} images), "
              "apprentissage sur σ ∈ [5, 50]/255\n",
              "| Méthode | " + " | ".join(f"{s}/255" for s in niveaux) + " |",
              "| --- |" + " --- |" * len(niveaux)]
    lignes += [f"| {m} | " + " | ".join(f"{v:.2f}" for v in res[m]) + " |" for m in methodes]
    gain = [c - max(f, d) for c, f, d in zip(*(res[m] for m in list(methodes)[3:0:-1]))]
    lignes.append("| **Gain CNN − meilleure référence** | " + " | ".join(f"{g:+.2f}" for g in gain) + " |")
    tableau = "\n".join(lignes)
    print(tableau)
    with open(chemin_sortie("controles", "gaussien_psnr_sigma.md"), "w") as f:
        f.write(tableau + "\n")
    with open(chemin_sortie("controles", "gaussien_psnr_sigma.json"), "w") as f:
        json.dump({"sigma_255": niveaux, "psnr": res}, f, ensure_ascii=False, indent=1)

    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4))
    for m, style in zip(methodes, (":", "--", "-.", "-")):
        ax.plot(niveaux, res[m], style, marker="o", ms=4, label=m)
    ax.axvspan(5, 50, color="tab:green", alpha=0.08, label="σ vus à l'apprentissage")
    ax.set(xlabel="σ du bruit (×1/255)", ylabel="PSNR (dB)", title="Test : PSNR en fonction du niveau de bruit")
    ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(chemin_sortie("controles", "gaussien_psnr_sigma.png"), dpi=120)
    plt.close(fig)

    # Exemples : une ligne par niveau de bruit, toujours la même fenêtre
    i = len(test_p) // 3
    exemples = [15, 30, 50, 75]
    cols = list(methodes)[:2] + list(methodes)[3:] + ["Propre"]
    fig, ax = plt.subplots(len(exemples), len(cols) + 1, figsize=(2.4 * (len(cols) + 1), 2.5 * len(exemples)))
    for r, s in enumerate(exemples):
        x = bruites[s][i:i + 1]
        sortie = None
        for c, m in enumerate(cols):
            im = cible[i] if m == "Propre" else jnp.clip(methodes[m](x)[0], 0, 1)
            ax[r, c].imshow(np.asarray(im[..., 0]), cmap="gray", vmin=0, vmax=1)
            if m != "Propre":
                ax[r, c].set_xlabel(f"{float(psnr(im, cible[i])):.1f} dB", fontsize=8)
            if m.startswith("CNN"):
                sortie = im
            if r == 0:
                ax[r, c].set_title(m.split(" (")[0], fontsize=9)
        e = ax[r, -1].imshow(np.asarray(jnp.abs(sortie - cible[i])[..., 0]), cmap="magma", vmin=0, vmax=0.1)
        fig.colorbar(e, ax=ax[r, -1], fraction=0.046)
        if r == 0:
            ax[r, -1].set_title("|erreur| du CNN", fontsize=9)
        ax[r, 0].set_ylabel(f"σ = {s}/255" + (" (hors apprentissage)" if s > 50 else ""), fontsize=9)
        for a in ax[r]:
            a.set_xticks([]); a.set_yticks([])
    fig.tight_layout()
    fig.savefig(chemin_sortie("controles", "gaussien_exemples.png"), dpi=120)
    plt.close(fig)
    print("figures :", chemin_sortie("controles", "gaussien_psnr_sigma.png"), "et gaussien_exemples.png")


# --- 2 et 3. Entraînement -----------------------------------------------------
def entrainer(args):
    mode = args.commande
    T = 5 if mode == "gaussien" else T_FILM
    n_frames = args.n_frames or T
    assert n_frames <= T, f"--n-frames doit être <= {T} en mode {mode}"
    iters = args.iters or (3000 if mode == "gaussien" else 10_000)
    train, val, _ = charger_donnees(args.donnees)
    val_v, val_p = jeu_validation(val, T, mode)

    val_r = None
    if args.realiste:                                      # validation : aussi avec défauts réalistes
        f = jax.jit(lambda k, x: random_film_mixte(k, x, 0.0, 0.0, realiste=True))
        val_rp = val_p[::3]                                # un tiers : validation deux fois moins longue
        val_r = jnp.concatenate([f(jax.random.fold_in(jax.random.PRNGKey(7), i), val_rp[i:i + 8])
                                 for i in range(0, len(val_rp), 8)])      # par 8 : mémoire

    model = MODELES[args.modele](n_frames=n_frames, rngs=nnx.Rngs(0))
    if args.depart:
        depart = charger(args.depart)
        if dict(depart.config) == dict(model.config):
            model = depart
        elif hasattr(model, "partir_de"):
            model.partir_de(depart)
        else:
            raise SystemExit("--depart : ce modèle ne peut pas reprendre ces poids")
        print("poids de départ :", args.depart)
    opt, pas = faire_optimiseur(model, args.lr, iters), faire_pas(args.perte)
    vieillissement = (degrade if mode == "gaussien" else partial(random_film_mixte, realiste=True) if args.realiste
                      else random_film_mixte if args.mixte else random_film)

    @jax.jit
    def tirer_lot(key):
        k1, k2 = jax.random.split(key)
        propre = get_batch(k1, train, B=args.lot, T=T)
        return vieillissement(k2, propre), propre

    nom = mode + ("" if args.modele == "stack" else f"_{args.modele}") + f"_{n_frames}img" + ("_realiste" if args.realiste else "_mixte" if args.mixte else "") + ("" if args.perte == "l1" else f"_{args.perte}") + suffixe(args)
    os.makedirs(SORTIE, exist_ok=True)
    chemin = os.path.join(SORTIE, nom + ".npz")
    refs = {"entrée": psnr_moyen(val_v[:, T // 2], val_p),
            "filtre gaussien": max(psnr_moyen(filtre_gaussien(val_v, s), val_p)
                                   for s in (0.5, 0.75, 1.0, 1.5, 2.0)),
            "médiane": psnr_moyen(mediane_temporelle(val_v), val_p)}
    print(f"{nom} : {nb_parametres(model)} paramètres, {iters} itérations, lots de {args.lot}")
    print("validation, références :", " | ".join(f"{r} {v:.2f} dB" for r, v in refs.items()), flush=True)

    # Les lots ne dépendent que de la graine : identiques pour les CNN 1 et 9 images
    cle = jax.random.PRNGKey(2)
    hist, cumul, meilleur, t0 = [], [], -np.inf, time.perf_counter()
    for i in range(1, iters + 1):
        vieilli, propre = tirer_lot(jax.random.fold_in(cle, i))
        cumul.append(pas(model, opt, vieilli, propre))
        if i % args.valider_tous_les == 0 or i == iters:
            perte, p = float(jnp.stack(cumul).mean()), psnr_modele(model, val_v, val_p)
            if not np.isfinite(perte):
                raise SystemExit("perte non finie : réduire --lr")
            cumul, detail = [], ""
            if val_r is not None:                          # on garde le meilleur compromis
                pr = psnr_modele(model, val_r, val_rp)
                detail, p = f" (ancienne {p:.2f}, réaliste {pr:.2f})", (p + pr) / 2
            hist.append((i, perte, p))
            marque = ""
            if p > meilleur:
                meilleur, marque = p, "  <- meilleur, sauvegardé"
                sauver(chemin, model)
            ecoule = time.perf_counter() - t0
            print(f"it {i:6d} | perte {perte:.5f} | val {p:.2f} dB{detail} | {ecoule / 60:.1f} min, "
                  f"reste ~{ecoule / i * (iters - i) / 60:.1f} min{marque}", flush=True)
            tracer_courbes(nom, hist, refs)
    print(f"meilleur PSNR de validation : {meilleur:.2f} dB | {chemin}")


def tracer_courbes(nom, hist, refs):
    dossier = "controles" if nom.startswith("gaussien") else "entrainements"
    with open(chemin_sortie(dossier, nom + "_courbes.json"), "w") as f:
        json.dump({"historique": hist, "references": refs}, f, ensure_ascii=False)
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    it, perte, p = zip(*hist)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].semilogy(it, perte, marker=".")
    ax[0].set(xlabel="itération", title="Perte d'apprentissage")
    ax[1].plot(it, p, marker=".", label="modèle")
    for (r, v), style in zip(refs.items(), (":", "--", "-.")):
        ax[1].axhline(v, color="gray", ls=style, label=r)
    ax[1].set(xlabel="itération", title="PSNR de validation (dB)")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(chemin_sortie(dossier, nom + "_courbes.png"), dpi=120)
    plt.close(fig)


# --- 4. Comparaison sur le test -----------------------------------------------
def comparer(args):
    """Scores par défaut sur le test. Toutes les méthodes, références comprises, voient les mêmes
    fenêtres vieillies de 9 images et sont jugées sur la même image centrale."""
    modeles, suf = {}, suffixe(args)
    option = "" if args.donnees == "synthetique" else f" --donnees {args.donnees}"
    for n in (1, 9):
        chemin = os.path.join(SORTIE, f"film_{n}img{suf}.npz")
        if not os.path.exists(chemin):
            raise SystemExit(f"modèle absent : lancer d'abord « python entrainement.py film --n-frames {n}{option} »")
        modeles[f"CNN {n} image" + "s" * (n > 1)] = charger(chemin)

    if args.modele != "stack" or args.mixte:               # modèle de plus, et fichiers de sortie à part
        n = args.n_frames or T_FILM
        etiquette = ("" if args.modele == "stack" else f"_{args.modele}") + f"_{n}img" + "_mixte" * args.mixte
        option = f" --n-frames {n}" + " --mixte" * args.mixte + option
        chemin = os.path.join(SORTIE, f"film{etiquette}{suf}.npz")
        if not os.path.exists(chemin):
            raise SystemExit(f"modèle absent : lancer d'abord « python entrainement.py film --modele {args.modele}{option} »")
        modeles[f"CNN {etiquette[1:].replace('_', ' ')}"] = charger(chemin)
        suf = f"{etiquette}{suf}"

    train, val, test = charger_donnees(args.donnees)
    _, k_acp, _, k_test = jax.random.split(jax.random.PRNGKey(0), 4)
    test_p = fenetres(test, T_FILM)

    # Réglage des références sur la validation, jamais sur le test
    val_v, val_p = jeu_validation(val, T_FILM, "film")
    # Images DAVIS 25 fois plus grandes : une seule par vidéo pour l'ACP (sinon ~13 Go de patchs)
    # et des lots plus petits. L'ACP ne garde de toute façon que 200 000 patchs.
    grand = args.donnees == "davis"
    mu, Vt, _ = ajuster_acp(k_acp, train[:, ::train.shape[1] if grand else 4])
    pas_acp = 16 if grand else len(val_v)
    sigma = max((0.5, 0.75, 1.0, 1.5, 2.0), key=lambda s: psnr_moyen(filtre_gaussien(val_v, s), val_p))
    kc = max((2, 4, 8, 12, 16, 24, 32), key=lambda k: psnr_moyen(jnp.concatenate(
        [acp_patchs(val_v[i:i + pas_acp], mu, Vt, k) for i in range(0, len(val_v), pas_acp)]), val_p))
    med = {n: psnr_moyen(mediane_temporelle(val_v[:, T_FILM // 2 - n // 2:T_FILM // 2 + n // 2 + 1]), val_p)
           for n in (3, 5, 7, 9)}
    nm = max(med, key=med.get)
    d = T_FILM // 2 - nm // 2

    methodes = {
        "Entrée vieillie": (jax.jit(lambda x: x[:, T_FILM // 2]), "—"),
        f"Filtre gaussien (σ={sigma})": (jax.jit(lambda x: filtre_gaussien(x, sigma)), "—"),
        f"Médiane temporelle ({nm} images)": (jax.jit(lambda x: mediane_temporelle(x[:, d:d + nm])), "—"),
        f"ACP de patchs 8×8 (k={kc})": (jax.jit(lambda x: acp_patchs(x, mu, Vt, kc)), str(mu.size * (kc + 1))),
    }
    for nom, m in modeles.items():
        methodes[nom] = ((lambda x, m=m: predire(m, x)), str(nb_parametres(m)))

    # Taille de lot qui divise le jeu : pas de recompilation pendant le chronométrage
    lot = next(b for b in range(16 if grand else 64, 0, -1) if len(test_p) % b == 0)
    res = {m: {} for m in methodes}
    for i, sc in enumerate(SCENARIOS):
        vieilli = vieillir(jax.random.fold_in(k_test, i), test_p, sc)
        for m, (f, _) in methodes.items():
            res[m][sc] = evaluer(f, vieilli, test_p, lot)
        print(f"  {sc} : fait", flush=True)

    noms, lignes = list(SCENARIOS), []
    for titre, j, fmt in [("PSNR (dB)", 0, "{:.2f}"), ("SSIM", 1, "{:.3f}")]:
        lignes += [f"\n**{titre}** — test ({len(test_p)} fenêtres de {T_FILM} images), image centrale\n",
                   "| Méthode | " + " | ".join(noms) + " | Paramètres | Temps / image (ms) |",
                   "| --- |" + " --- |" * (len(noms) + 2)]
        for m, (_, np_) in methodes.items():
            lignes.append(f"| {m} | " + " | ".join(fmt.format(res[m][n][j]) for n in noms)
                          + f" | {np_} | {res[m]['Tous défauts'][2]:.2f} |")
        if j == 0:
            lignes.append("| **Gain 9 images − 1 image** | " + " | ".join(
                f"{res['CNN 9 images'][n][0] - res['CNN 1 image'][n][0]:+.2f}" for n in noms) + " | | |")
    tableau = "\n".join(lignes)
    print(tableau)
    with open(chemin_sortie("comparaisons", f"comparaison{suf}.md"), "w") as f:
        f.write(tableau + "\n")
    with open(chemin_sortie("comparaisons", f"comparaison{suf}.json"), "w") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)

    # Figure : vieilli / médiane / CNN / propre (dernier scénario = 'Tous défauts')
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cols = [m for m in methodes if not m.startswith(("Filtre", "ACP"))]
    idx = np.linspace(0, len(test_p) - 1, 5).astype(int)
    fig, ax = plt.subplots(len(idx), len(cols) + 1, figsize=(2.4 * (len(cols) + 1), 2.5 * len(idx)))
    for r, i in enumerate(idx):
        cible = test_p[i, T_FILM // 2]
        for c, m in enumerate(cols + ["Propre"]):
            im = cible if m == "Propre" else jnp.clip(methodes[m][0](vieilli[i:i + 1])[0], 0, 1)
            ax[r, c].imshow(np.asarray(im[..., 0]), cmap="gray", vmin=0, vmax=1)
            ax[r, c].set_xticks([]); ax[r, c].set_yticks([])
            if m != "Propre":
                ax[r, c].set_xlabel(f"{float(psnr(im, cible)):.1f} dB", fontsize=8)
            if r == 0:
                ax[r, c].set_title(m.split(" (")[0], fontsize=9)
    fig.tight_layout()
    fig.savefig(chemin_sortie("comparaisons", f"comparaison_exemples{suf}.png"), dpi=120)
    print("résultats :", os.path.join(SORTIE, "comparaisons"))


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("commande", choices=["surapprentissage", "gaussien", "analyse-gaussien", "film", "comparer"])
    a.add_argument("--n-frames", type=int, help="images vues par le modèle (défaut : toute la fenêtre)")
    a.add_argument("--iters", type=int)
    a.add_argument("--lot", type=int, default=16)
    a.add_argument("--lr", type=float, default=1e-3)
    a.add_argument("--perte", choices=list(PERTES), default="l1")
    a.add_argument("--valider-tous-les", type=int, default=500)
    a.add_argument("--modele", choices=list(MODELES), default="stack",
                   help="« lumi » : 9 images pour la luminosité, 1 pour la correction locale ; « recal » : "
                        "lumi + 4 voisines recalées "
                        "(« film » ; avec « comparer », l'ajoute au tableau)")
    a.add_argument("--mixte", action="store_true",
                   help="ajoute 10 %% de séquences intactes et 20 %% de peu abîmées à l'apprentissage "
                        "(« film » ; avec « comparer », ajoute ce modèle au tableau)")
    a.add_argument("--realiste", action="store_true",
                   help="« film » : comme --mixte, avec en plus gros grain, plaques, traînées et compression")
    a.add_argument("--depart", help="« film » : modèle .npz dont on reprend les poids")
    a.add_argument("--donnees", choices=["synthetique", "davis"], default="synthetique",
                   help="vidéos utilisées, pour « film » et « comparer » seulement")
    args = a.parse_args()
    if args.donnees != "synthetique" and args.commande not in ("film", "comparer"):
        a.error("--donnees davis n'est prévu que pour « film » et « comparer »")
    if args.mixte and args.commande not in ("film", "comparer"):
        a.error("--mixte n'est prévu que pour « film » et « comparer »")
    if (args.realiste or args.depart) and args.commande != "film":
        a.error("--realiste et --depart ne sont prévus que pour « film »")
    if args.modele != "stack" and args.commande not in ("film", "comparer"):
        a.error("--modele n'est prévu que pour « film » et « comparer »")
    {"surapprentissage": surapprentissage, "gaussien": entrainer,
     "analyse-gaussien": analyse_gaussien, "film": entrainer, "comparer": comparer}[args.commande](args)
