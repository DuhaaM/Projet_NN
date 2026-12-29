"""Restaure une vidéo avec un modèle entraîné par entrainement.py.

    python restaurer_video.py ma_video.mp4
    python restaurer_video.py                              # demande le chemin de la vidéo
    python restaurer_video.py ma_video.mp4 --modele resultats_semaine3/film_1img.npz
    python restaurer_video.py ma_video.mp4 --comparer      # avant | après côte à côte
    python restaurer_video.py videos_synthetiques/video_364.gif --taille 64 --vieillir --comparer
                                                           # vieillit d'abord une vidéo propre
    python restaurer_video.py ma_video.mp4 --stabiliser    # corrige aussi le tremblement

Par défaut, le résultat est écrit à côté de la vidéo : ma_video_restauree.mp4.
Le modèle a appris sur des images 64x64 : les gifs de videos_synthetiques/ sont agrandis 4 fois,
d'où --taille 64. Sur une grande vidéo, --taille accélère aussi beaucoup le calcul.
Les .gif marchent directement ; pour .mp4, .avi, .mov... : pip install imageio-ffmpeg
En couleur, seule la luminance est restaurée (modèle en niveaux de gris). Le son n'est pas conservé.
"""
import argparse, os, time, warnings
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


def lire_images(lecteur, taille, maxi):
    """Images RGB float32 (H, W, 3) dans [0, 1], une par une."""
    for i, im in enumerate(lecteur):
        if maxi and i >= maxi:
            return
        im = Image.fromarray(np.asarray(im)).convert("RGB")
        if taille and max(im.size) > taille:
            r = taille / max(im.size)
            im = im.resize([max(1, round(c * r)) for c in im.size], Image.LANCZOS)
        yield np.asarray(im, np.float32) / 255


def creer_sortie(chemin, fps):
    if est_gif(chemin):
        return imageio.get_writer(chemin, duration=1000 / fps, loop=0)
    return imageio.get_writer(chemin, format="FFMPEG", fps=fps, quality=8, macro_block_size=1)


def en_octets(im):
    """uint8, dimensions paires (exigées par le codec H.264)."""
    im = np.pad(im, ((0, im.shape[0] % 2), (0, im.shape[1] % 2), (0, 0)), mode="edge")
    return (np.clip(im, 0, 1) * 255 + 0.5).astype(np.uint8)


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
    a.add_argument("--modele", default=os.path.join(ICI, "resultats_semaine3", "film_9img.npz"))
    a.add_argument("--sortie", help="défaut : <video>_restauree.<ext>")
    a.add_argument("--comparer", action="store_true", help="écrit avant | après côte à côte")
    a.add_argument("--vieillir", action="store_true", help="ajoute d'abord des défauts synthétiques")
    a.add_argument("--stabiliser", action="store_true",
                   help="corrige le tremblement avant le réseau (charge toute la vidéo en mémoire)")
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

    images = lire_images(lecteur, args.taille, args.max_images)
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

    ecrivain, faits, t0, affiche = None, 0, time.perf_counter(), 0.0
    try:
        for lot in par_lots(fenetres_glissantes(images, model.n_frames), args.lot):
            x = np.stack([f for _, f in lot])[..., None]   # (B, n_frames, H, W, 1)
            if len(x) < args.lot:                          # dernier lot complété : pas de recompilation
                x = np.concatenate([x, np.repeat(x[-1:], args.lot - len(x), 0)])
            restaurees = np.asarray(predire(model, x))[:len(lot)]
            if ecrivain is None:
                ecrivain = creer_sortie(sortie, fps)
            for j, ((im, f), r) in enumerate(zip(lot, restaurees)):
                # Correction de luminance ajoutée aux trois canaux : la teinte est conservée
                r = im + (np.clip(r, 0, 1) - f[len(f) // 2][..., None])
                avant = im if originales is None else originales[faits + j]
                ecrivain.append_data(en_octets(np.concatenate([avant, r], 1) if args.comparer else r))
            faits += len(lot)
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
