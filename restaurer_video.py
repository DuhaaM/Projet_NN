"""Restaure une vidéo avec un modèle entraîné par entrainement.py.

    python restaurer_video.py ma_video.mp4
    python restaurer_video.py                              # demande le chemin de la vidéo
    python restaurer_video.py ma_video.mp4 --modele resultats_semaine3/film_1img.npz
    python restaurer_video.py ma_video.mp4 --comparer      # avant | après côte à côte
    python restaurer_video.py videos_synthetiques/video_364.gif --taille 64 --vieillir --comparer
                                                           # vieillit d'abord une vidéo propre
    python restaurer_video.py ma_video.mp4 --stabiliser    # corrige aussi le tremblement
    python restaurer_video.py ma_video.mp4 --temporel      # retire aussi poussières et grain à
                                                           # l'aide des images voisines

Avant la restauration, la vidéo est analysée et préparée automatiquement :
  - images en double régulières (film à 16 i/s converti en 24, par exemple) : retirées, et la
    cadence est ajustée pour garder la même durée (--garder-doublons pour les laisser) ;
  - pixels rectangulaires (image stockée écrasée) : vraies proportions rétablies ;
  - bandes noires autour de l'image : coupées (--garder-bandes pour les laisser) ;
  - avec --stabiliser, bords étirés par le déplacement des images : rognés (--garder-bords).

Par défaut, le résultat est écrit à côté de la vidéo : ma_video_restauree.mp4.
Le modèle a appris sur des images 64x64 : les gifs de videos_synthetiques/ sont agrandis 4 fois,
d'où --taille 64. Sur une grande vidéo, --taille accélère aussi beaucoup le calcul, mais une
taille trop petite fait prendre les petits visages pour des poussières (préférer 640 à 427).
--taille s'applique à l'image une fois les bandes noires coupées.
Les .gif marchent directement ; pour .mp4, .avi, .mov... : pip install imageio-ffmpeg
En couleur, seule la luminance est restaurée (modèle en niveaux de gris). Le son n'est pas conservé.
"""
import argparse, os, re, subprocess, time, warnings
from collections import deque
import numpy as np
import imageio.v2 as imageio
from PIL import Image

ICI = os.path.dirname(os.path.abspath(__file__))
LUM = np.array([0.299, 0.587, 0.114], np.float32)          # comme dans degrade_film.py


# --- Lecture et écriture ------------------------------------------------------
def est_gif(chemin):
    return chemin.lower().endswith(".gif")


def verifier_ffmpeg(*chemins):
    """Tout ce qui n'est pas un .gif passe par ffmpeg : autant le savoir avant de calculer."""
    if all(est_gif(c) for c in chemins):
        return
    try:
        import imageio_ffmpeg  # noqa: F401
    except ImportError:
        raise SystemExit("les formats autres que .gif demandent ffmpeg :\n"
                         f"    {os.path.join('.venv', 'bin', 'python')} -m pip install imageio-ffmpeg")
    # ffmpeg est lancé par fork + exec immédiat : l'avertissement de JAX est sans objet ici
    warnings.filterwarnings("ignore", message=r"os\.fork\(\) was called")


def ouvrir(chemin):
    """-> (lecteur, images par seconde, nombre d'images ou None)."""
    try:
        lecteur = imageio.get_reader(chemin, **({} if est_gif(chemin) else {"format": "FFMPEG"}))
        meta = lecteur.get_meta_data()
    except Exception as e:                                 # fichier abîmé, format inconnu...
        raise SystemExit(f"impossible de lire {chemin} : {e}")
    if meta.get("fps"):
        fps = float(meta["fps"])
    else:                                                  # gif : durée d'une image en ms
        fps = 1000 / (meta.get("duration") or 100)
    try:
        n = lecteur.count_frames() if hasattr(lecteur, "count_frames") else lecteur.get_length()
        n = int(n) if np.isfinite(n) else None
    except Exception:                                      # sert seulement à estimer la durée
        n = None
    return lecteur, fps, n


def rapport_pixels(chemin):
    """Largeur / hauteur d'un pixel. Beaucoup de films numérisés ont des pixels rectangulaires :
    368x480 stockés pour une image affichée en 640x480, par exemple. 1 si l'information manque."""
    if est_gif(chemin):
        return 1.0
    import imageio_ffmpeg
    infos = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-i", chemin],
                           capture_output=True, text=True, errors="replace").stderr
    m = re.search(r"Video:.*?SAR (\d+):(\d+)", infos)
    r = int(m[1]) / int(m[2]) if m and int(m[1]) and int(m[2]) else 1.0
    return r if 0.25 <= r <= 4 else 1.0


def lire_images(lecteur, taille, maxi, cadre=None, retirer=(), pixels=1.0):
    """Images RGB float32 (H, W, 3) dans [0, 1], une par une. cadre : (haut, bas, gauche, droite)
    à garder ; retirer : numéros des images à sauter. maxi compte les images lues.
    pixels : largeur / hauteur d'un pixel ; l'image est remise à ses vraies proportions."""
    for i, im in enumerate(lecteur):
        if maxi and i >= maxi:
            return
        if i in retirer:
            continue
        im = Image.fromarray(np.asarray(im)).convert("RGB")
        if cadre:
            h, b, g, d = cadre
            im = im.crop((g, h, d, b))
        l, h = im.width * pixels, im.height
        r = min(1, taille / max(l, h)) if taille else 1
        voulue = (max(1, round(l * r)), max(1, round(h * r)))
        if voulue != im.size:
            im = im.resize(voulue, Image.LANCZOS)          # un seul redimensionnement
        yield np.asarray(im, np.float32) / 255


def creer_sortie(chemin, fps):
    if est_gif(chemin):
        return imageio.get_writer(chemin, duration=1000 / fps, loop=0)
    return imageio.get_writer(chemin, format="FFMPEG", fps=fps, quality=8, macro_block_size=1)


def en_octets(im):
    """uint8, dimensions paires (exigées par le codec H.264)."""
    im = np.pad(im, ((0, im.shape[0] % 2), (0, im.shape[1] % 2), (0, 0)), mode="edge")
    return (np.clip(im, 0, 1) * 255 + 0.5).astype(np.uint8)


# --- Préparation : doublons, bandes noires, bords étirés ----------------------
NOIR = 16 / 255          # luminance sous laquelle une ligne ou une colonne est noire
PERIODES = range(2, 7)   # une image en double sur 2, 3... 6


def trouver_doublons(ecarts):
    """ecarts[i] : écart moyen entre les images i et i+1. -> (période, images à retirer) ou None.
    Seuls des doublons RÉGULIERS sont retirés : une scène immobile, où toutes les images se
    ressemblent, n'est pas touchée. Exactement une image est retirée par bloc de `période`
    images : la cadence reste constante même si le rythme se décale à un changement de plan."""
    e = np.asarray(ecarts, np.float64)
    if len(e) < 12:
        return None
    # Seuil relatif aux images proches : la compression rend les doublons légèrement différents
    local = np.array([np.percentile(e[max(0, i - 6):i + 7], 75) for i in range(len(e))])
    n, double = len(e) + 1, np.flatnonzero(e < 0.25 * local) + 1
    if len(double) < 4:                                    # double : images i identiques à i-1
        return None
    pas = np.diff(double)
    p = int(np.median(pas))
    # Un passage immobile peut masquer des doublons : écart multiple de p, et 60 % suffisent
    if p not in PERIODES or (pas % p == 0).mean() < 0.8 or not 0.6 * n < len(double) * p < 1.15 * n:
        return None
    retirer, paires, double = set(), set(), set(double.tolist())
    for d in range(0, n, p):
        # Paires (k-1, k) touchant le bloc : on retire celle des deux images qui est dans le bloc
        bloc = range(d, min(d + p, n))
        choix = [k for k in range(d, d + p + 1) if k in double and k not in paires]
        if not choix and len(bloc) == p:                   # coupe ou passage immobile : la plus proche
            choix = [min((k for k in range(max(d, 1), min(d + p, n - 1) + 1) if k not in paires),
                         key=lambda k: e[k - 1])]
        if choix:
            k = choix[0]
            paires.add(k)
            retirer.add(k if k in bloc else k - 1)
    return p, retirer


def trouver_cadre(maximum, lignes, colonnes):
    """maximum (H, W) : luminance maximale de chaque pixel au cours du temps ; lignes, colonnes :
    maximum au cours du temps de leur luminance moyenne. -> (haut, bas, gauche, droite) ou None."""
    def bornes(profil):
        n, clair = len(profil), np.flatnonzero(profil > NOIR)
        if not len(clair):
            return None
        a, b = clair[0], clair[-1] + 1
        marge = max(1, round(0.01 * n))                    # transition floue et coins arrondis
        a = a + marge if a >= marge else 0
        b = b - marge if n - b >= marge else n
        return int(a), int(b - (b - a) % 2)                # dimensions paires (H.264)

    v, h = bornes(lignes), bornes(colonnes)
    H, W = maximum.shape
    if v is None or h is None or (v[1] - v[0] >= H - 1 and h[1] - h[0] >= W - 1):
        return None
    if v[1] - v[0] < 0.4 * H or h[1] - h[0] < 0.4 * W:
        return None                                        # peu plausible : on ne coupe rien
    # Des objets clairs sur fond noir ne sont pas une image entourée de bandes
    if (maximum[v[0]:v[1], h[0]:h[1]] > NOIR).mean() < 0.95:
        return None
    return (*v, *h)


def analyser(chemin, maxi):
    """Première lecture de la vidéo. -> (doublons, cadre)."""
    lecteur, _, _ = ouvrir(chemin)
    ecarts, avant, maximum, lignes, colonnes = [], None, None, None, None
    try:
        for i, im in enumerate(lecteur):
            if maxi and i >= maxi:
                break
            im = Image.fromarray(np.asarray(im)).convert("L")
            g = np.asarray(im, np.float32) / 255
            petit = np.asarray(im.resize((min(160, im.width), min(120, im.height)), Image.BOX), np.float32) / 255
            if avant is None:
                maximum, lignes, colonnes = g, g.mean(1), g.mean(0)
            else:
                ecarts.append(np.abs(petit - avant).mean())
                maximum = np.maximum(maximum, g)
                lignes, colonnes = np.maximum(lignes, g.mean(1)), np.maximum(colonnes, g.mean(0))
            avant = petit
    finally:
        lecteur.close()
    if avant is None:
        raise SystemExit("aucune image lue dans la vidéo")
    return trouver_doublons(ecarts), trouver_cadre(maximum, lignes, colonnes)


def cadre_stable(corr, forme):
    """Zone (haut, bas, gauche, droite) jamais étirée par les corrections (N, 2) en (dy, dx)."""
    H, W = forme[:2]
    # tolérance : un décalage de quelques centièmes de pixel ne coûte pas une ligne
    (h, g), (b, d) = (np.ceil(np.maximum(s * corr, 0).max(0) - 0.05).astype(int) for s in (1, -1))
    b, d = H - b, W - d
    return h, b - (b - h) % 2, g, d - (d - g) % 2


# --- Restauration -------------------------------------------------------------
def fenetres_glissantes(images, n):
    """Pour chaque image : (image, fenêtre (n, H, W) de luminances centrée sur elle).
    Première et dernière images répétées aux bords. Seules n images restent en mémoire."""
    k, tampon = n // 2, deque(maxlen=n)

    def sortie():
        return tampon[k][0], np.stack([gris for _, gris in tampon])

    for im in images:
        e = (im, im @ LUM)
        if not tampon:
            tampon.extend([e] * k)
        tampon.append(e)
        if len(tampon) == n:
            yield sortie()
    if not tampon:
        raise SystemExit("aucune image lue dans la vidéo")
    fin = tampon[-1]
    for _ in range(k):
        tampon.append(fin)
        if len(tampon) == n:
            yield sortie()


def par_lots(elements, taille):
    lot = []
    for e in elements:
        lot.append(e)
        if len(lot) == taille:
            yield lot
            lot = []
    if lot:
        yield lot


def vieillir_images(images, graine):
    """Défauts de pellicule synthétiques, en niveaux de gris (charge toute la vidéo en mémoire)."""
    import jax, jax.numpy as jnp
    from degrade_film import degrade_film
    x = jnp.asarray(np.stack([im @ LUM for im in images]))[None, ..., None]
    for im in np.asarray(degrade_film(jax.random.PRNGKey(graine), x))[0]:
        yield np.repeat(im, 3, axis=-1)


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("video", nargs="?", help="vidéo à restaurer (demandée si absente)")
    a.add_argument("--modele", default=os.path.join(ICI, "resultats_semaine3",
                                                         "film_lumi_9img_mixte_recentre_davis.npz"),
                   help="défaut : LumiCNN 9 images, entraîné sur DAVIS avec le mélange")
    a.add_argument("--sortie", help="défaut : <video>_restauree.<ext>")
    a.add_argument("--comparer", action="store_true", help="écrit avant | après côte à côte")
    a.add_argument("--vieillir", action="store_true", help="ajoute d'abord des défauts synthétiques")
    a.add_argument("--stabiliser", action="store_true",
                   help="corrige le tremblement avant le réseau (charge toute la vidéo en mémoire)")
    a.add_argument("--temporel", action="store_true",
                   help="après le réseau, nettoie chaque image à l'aide de ses voisines (plus lent)")
    a.add_argument("--garder-doublons", action="store_true", help="ne retire pas les images en double")
    a.add_argument("--garder-bandes", action="store_true", help="ne coupe pas les bandes noires")
    a.add_argument("--garder-bords", action="store_true",
                   help="ne rogne pas les bords étirés par --stabiliser")
    a.add_argument("--graine", type=int, default=0, help="graine de --vieillir")
    a.add_argument("--taille", type=int, help="réduit le plus grand côté à cette taille (pixels)")
    a.add_argument("--max-images", type=int, help="ne traite que le début de la vidéo")
    a.add_argument("--lot", type=int, default=4, help="images traitées à la fois")
    a.add_argument("--ecraser", action="store_true", help="remplace la sortie si elle existe")
    args = a.parse_args()
    for nom in ("taille", "max_images", "lot"):
        if getattr(args, nom) is not None and getattr(args, nom) < 1:
            a.error(f"--{nom.replace('_', '-')} doit être positif")

    video = args.video or input("Chemin de la vidéo : ").strip().strip("'\"")
    video = os.path.expanduser(video)
    for f in (video, args.modele):
        if not os.path.isfile(f):
            raise SystemExit(f"fichier introuvable : {f}")
    base, ext = os.path.splitext(video)
    sortie = args.sortie or f"{base}_restauree{ext}"
    if os.path.exists(sortie):
        if os.path.samefile(sortie, video):
            raise SystemExit("la sortie ne peut pas être la vidéo d'origine")
        if not args.ecraser:
            raise SystemExit(f"{sortie} existe déjà : ajouter --ecraser ou changer --sortie")

    verifier_ffmpeg(video, sortie)
    from flax import nnx                                   # import lent : après les vérifications
    from modele import charger
    model = charger(args.modele)
    predire = nnx.jit(lambda m, x: m(x))

    lecteur, fps, n = ouvrir(video)
    if args.max_images:
        n = min(n or args.max_images, args.max_images)
    print(f"{video} : {n or '?'} images à {fps:.1f} i/s | {os.path.basename(args.modele)} "
          f"({model.n_frames} image{'s' * (model.n_frames > 1)})", flush=True)

    doublons = cadre = None
    if not (args.garder_doublons and args.garder_bandes):
        doublons, cadre = analyser(video, args.max_images)
    if args.garder_doublons:
        doublons = None
    if args.garder_bandes:
        cadre = None
    if doublons:
        p, retirer = doublons
        fps *= (p - 1) / p
        n = n and max(n - len(retirer), 0)
        print(f"doublons : une image sur {p} retirée ({len(retirer)}), sortie à {fps:.2f} i/s (même durée)", flush=True)
    pixels = rapport_pixels(video)
    if pixels != 1:
        print(f"pixels rectangulaires ({pixels:.2f}) : image remise à ses vraies proportions", flush=True)
    if cadre:
        print(f"bandes noires coupées : image utile {cadre[3] - cadre[2]}x{cadre[1] - cadre[0]}", flush=True)

    images = lire_images(lecteur, args.taille, args.max_images, cadre, doublons[1] if doublons else (), pixels)
    if args.vieillir:
        images = vieillir_images(images, args.graine)

    originales = None                                      # pour --comparer : avant stabilisation
    if args.stabiliser:
        from stabiliser import stabiliser
        originales = list(images)
        if not originales:
            raise SystemExit("aucune image lue dans la vidéo")
        images, corr, coupes = stabiliser(originales, [im @ LUM for im in originales])
        print(f"stabilisation : {len(coupes)} plan(s), correction moyenne "
              f"{np.abs(corr).mean():.2f} px, maximale {np.abs(corr).max():.2f} px", flush=True)
        if not args.garder_bords:
            h, b, g, d = cadre_stable(corr, originales[0].shape)
            images = (im[h:b, g:d] for im in images)       # générateur : une image à la fois
            originales = [im[h:b, g:d] for im in originales]
            print(f"bords étirés rognés : image finale {d - g}x{b - h}", flush=True)

    def sorties_reseau():
        """-> (luminance restaurée, (image RGB, sa luminance)), une par une."""
        for lot in par_lots(fenetres_glissantes(images, model.n_frames), args.lot):
            x = np.stack([f for _, f in lot])[..., None]   # (B, n_frames, H, W, 1)
            if len(x) < args.lot:                          # dernier lot complété : pas de recompilation
                x = np.concatenate([x, np.repeat(x[-1:], args.lot - len(x), 0)])
            restaurees = np.asarray(predire(model, x))[:len(lot)]
            for (im, f), r in zip(lot, restaurees):
                yield np.clip(r[..., 0], 0, 1), (im, f[len(f) // 2].copy())

    resultats = sorties_reseau()
    if args.temporel:
        from filtre_temporel import filtrer
        resultats = filtrer(resultats)

    ecrivain, faits, t0, affiche = None, 0, time.perf_counter(), 0.0
    try:
        for r, (im, gris) in resultats:
            if ecrivain is None:
                ecrivain = creer_sortie(sortie, fps)
            # Correction de luminance ajoutée aux trois canaux : la teinte est conservée
            r = im + (r - gris)[..., None]
            avant = im if originales is None else originales[faits]
            ecrivain.append_data(en_octets(np.concatenate([avant, r], 1) if args.comparer else r))
            faits += 1
            t = time.perf_counter() - t0
            if t - affiche > 5:
                affiche = t
                reste = f", reste ~{t / faits * max(n - faits, 0) / 60:.1f} min" if n else ""
                print(f"  {faits}/{n or '?'} images | {t / 60:.1f} min{reste}", flush=True)
    finally:
        lecteur.close()
        if ecrivain is not None:
            ecrivain.close()
    print(f"{faits} images restaurées en {time.perf_counter() - t0:.1f} s : {sortie}")


if __name__ == "__main__":
    main()
