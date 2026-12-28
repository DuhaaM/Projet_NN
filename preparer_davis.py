"""Prépare de vraies vidéos (DAVIS 2017, 480p) pour l'entraînement.

    python preparer_davis.py                       # -> davis/clean_reel.npy
    python preparer_davis.py --hauteur 120 --images 20 --ecraser

Sortie : (N, T, H, W, 1), float32 dans [0, 1], le format attendu par donnees.py :
    train, val, test = charger_et_decouper(key, "davis/clean_reel.npy")
Une ligne = une vidéo : le découpage de donnees.py ne met donc jamais la même vidéo dans deux jeux.
Les noms des vidéos, dans l'ordre des lignes, sont dans clean_reel.json : d'abord les vidéos
« train » officielles de DAVIS, puis les « val ».

Chaque image est convertie en luminance, réduite (ce qui atténue le bruit et la compression JPEG
d'origine), puis recadrée au centre à une largeur commune. L'archive est lue sans être extraite.
"""
import argparse, io, json, os, zipfile
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from PIL import Image

ICI = os.path.dirname(os.path.abspath(__file__))
DAVIS = os.path.join(ICI, "davis")
LUM = np.array([0.299, 0.587, 0.114], np.float32)          # comme dans degrade_film.py
IMAGES, LISTES = "DAVIS/JPEGImages/480p/", "DAVIS/ImageSets/2017/"


def lister(archive):
    """-> [(nom, partie officielle, [images triées])], vidéos train puis val."""
    with zipfile.ZipFile(archive) as z:
        par_video = {}
        for f in sorted(z.namelist()):
            if f.startswith(IMAGES) and f.endswith(".jpg"):
                par_video.setdefault(f[len(IMAGES):].split("/")[0], []).append(f)
        return [(nom, partie, par_video[nom]) for partie in ("train", "val")
                for nom in z.read(f"{LISTES}{partie}.txt").decode().split()]


def lire_video(archive, fichiers, T, H):
    """T images consécutives prises au milieu de la vidéo -> (T, H, W, 1), W propre à la vidéo."""
    t0 = (len(fichiers) - T) // 2
    images = []
    with zipfile.ZipFile(archive) as z:
        for f in fichiers[t0:t0 + T]:
            im = Image.open(io.BytesIO(z.read(f))).convert("RGB")
            gris = Image.fromarray(np.asarray(im, np.float32) @ LUM / 255)     # flottants, mode F
            W = round(im.width * H / im.height)
            images.append(np.asarray(gris.resize((W, H), Image.LANCZOS)))
    return np.clip(np.stack(images), 0, 1)[..., None]      # LANCZOS peut dépasser un peu [0, 1]


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--archive", default=os.path.join(DAVIS, "DAVIS-2017-trainval-480p.zip"))
    a.add_argument("--sortie", default=os.path.join(DAVIS, "clean_reel.npy"))
    a.add_argument("--images", type=int, default=25, help="images par vidéo (la plus courte en a 25)")
    a.add_argument("--hauteur", type=int, default=240, help="hauteur finale en pixels")
    a.add_argument("--ecraser", action="store_true", help="remplace la sortie si elle existe")
    args = a.parse_args()
    if args.images < 9 or not 64 <= args.hauteur <= 480:
        a.error("il faut --images >= 9 et --hauteur entre 64 et 480")
    if not args.sortie.endswith(".npy"):
        a.error("--sortie doit finir par .npy")
    if not os.path.isfile(args.archive):
        raise SystemExit(f"archive introuvable : {args.archive}")
    if os.path.exists(args.sortie) and not args.ecraser:
        raise SystemExit(f"{args.sortie} existe déjà : ajouter --ecraser ou changer --sortie")

    videos = lister(args.archive)
    gardees = [v for v in videos if len(v[2]) >= args.images]
    for nom, _, f in videos:
        if len(f) < args.images:
            print(f"ignorée, trop courte ({len(f)} images) : {nom}")
    if not gardees:
        raise SystemExit("aucune vidéo assez longue : réduire --images")

    with ProcessPoolExecutor(max_workers=min(8, os.cpu_count() or 1)) as ex:
        taches = [ex.submit(lire_video, args.archive, f, args.images, args.hauteur) for _, _, f in gardees]
        clips = [t.result() for t in taches]

    W = min(c.shape[2] for c in clips)                 # largeur commune, recadrage centré
    clean = np.stack([c[:, :, (c.shape[2] - W) // 2:][:, :, :W] for c in clips])
    np.save(args.sortie, clean)
    with open(os.path.splitext(args.sortie)[0] + ".json", "w") as f:
        json.dump([{"nom": nom, "partie": partie} for nom, partie, _ in gardees], f, indent=1)
    print(f"{args.sortie} : {clean.shape}, {clean.nbytes / 1e9:.2f} Go, "
          f"valeurs {clean.min():.3f} à {clean.max():.3f}, moyenne {clean.mean():.3f}")


if __name__ == "__main__":
    main()
