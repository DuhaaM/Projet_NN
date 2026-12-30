"""Modèles de restauration (étape 4). Niveau 1 : CNN à images empilées, style DnCNN."""
import json
import numpy as np
import jax, jax.numpy as jnp
from flax import nnx


class StackCNN(nnx.Module):
    """Empile n_frames images en canaux, puis convolutions 2D ; sortie résiduelle.

    L'entrée peut contenir plus de n_frames images : le modèle ne garde que les n_frames
    centrales. Les CNN « 1 image » et « 9 images » reçoivent ainsi exactement les mêmes lots."""

    def __init__(self, n_frames=9, c=1, width=64, depth=8, *, rngs):
        assert n_frames % 2 == 1, "n_frames doit être impair (fenêtre centrée)"
        self.config = nnx.static(dict(n_frames=n_frames, c=c, width=width, depth=depth))
        self.n_frames = n_frames
        self.inp = nnx.Conv(n_frames * c, width, (3, 3), padding="SAME", rngs=rngs)
        self.mid = nnx.List([nnx.Conv(width, width, (3, 3), padding="SAME", rngs=rngs)
                             for _ in range(depth - 2)])
        # Dernière couche initialisée à 0 : au départ, sortie = image centrale vieillie
        self.out = nnx.Conv(width, c, (3, 3), padding="SAME",
                            kernel_init=nnx.initializers.zeros, rngs=rngs)

    def __call__(self, x):                                     # x : (B, T, H, W, C), T >= n_frames
        B, T, H, W, C = x.shape
        k, m = self.n_frames // 2, T // 2
        x = x[:, m - k:m + k + 1]                              # fenêtre centrale
        h = x.transpose(0, 2, 3, 1, 4).reshape(B, H, W, self.n_frames * C)
        h = nnx.relu(self.inp(h))
        for conv in self.mid:
            h = nnx.relu(conv(h))
        return x[:, k] + self.out(h)                           # image centrale + correction


class LumiCNN(nnx.Module):
    """Deux branches : 9 images pour la luminosité, 1 seule image pour la correction locale.

        y = gain * image centrale + décalage        (scintillement, global)
        sortie = y + correction locale(y)           (grain, poussières, rayures)

    Le gain et le décalage viennent des moyennes et écarts-types globaux des n_frames images :
    des voisines mal alignées ne peuvent donc pas abîmer les détails. Un seul gain par image :
    la légère pente spatiale du scintillement n'est pas modélisée."""

    def __init__(self, n_frames=9, c=1, width=64, depth=8, cachees=32, *, rngs):
        assert n_frames % 2 == 1, "n_frames doit être impair (fenêtre centrée)"
        self.config = nnx.static(dict(type="lumi", n_frames=n_frames, c=c, width=width,
                                      depth=depth, cachees=cachees))
        self.n_frames = n_frames
        self.lum1 = nnx.Linear(2 * n_frames, cachees, rngs=rngs)
        # Initialisée à 0 : au départ, gain = 1 et décalage = 0
        self.lum2 = nnx.Linear(cachees, 2, kernel_init=nnx.initializers.zeros, rngs=rngs)
        self.local = StackCNN(n_frames=1, c=c, width=width, depth=depth, rngs=rngs)

    def luminosite(self, x):
        """x : (B, n_frames, H, W, C) -> gain et décalage de l'image centrale, (B,) chacun."""
        k = self.n_frames // 2
        m = x.mean((2, 3, 4))
        s = jnp.sqrt(x.var((2, 3, 4)) + 1e-6)                  # 1e-6 : gradient fini si image unie
        centre = jnp.arange(self.n_frames) == k                # écarts au centre, et valeurs du centre
        f = jnp.concatenate([jnp.where(centre, m, m - m[:, k:k + 1]),
                             jnp.where(centre, s, s - s[:, k:k + 1])], 1)
        d = self.lum2(nnx.relu(self.lum1(f)))
        return 1 + d[:, 0], d[:, 1]

    def __call__(self, x):                                     # x : (B, T, H, W, C), T >= n_frames
        k, m = self.n_frames // 2, x.shape[1] // 2
        x = x[:, m - k:m + k + 1]
        gain, dec = self.luminosite(x)
        y = gain[:, None, None, None] * x[:, k] + dec[:, None, None, None]
        return self.local(y[:, None])


# --- Recalage des images voisines ---------------------------------------------
def _boite(x, r=2):
    """Moyenne sur (2r+1) x (2r+1) pixels de x (N, H, W), bords répliqués."""
    n = 2 * r + 1
    p = jnp.pad(x, ((0, 0), (r, r), (r, r)), mode="edge")
    p = jax.lax.reduce_window(p, 0.0, jax.lax.add, (1, n, 1), (1, 1, 1), "VALID")     # colonnes,
    return jax.lax.reduce_window(p, 0.0, jax.lax.add, (1, 1, n), (1, 1, 1), "VALID") / n ** 2   # puis lignes


def _lire(im, dy, dx):
    """im (N, H, W) lue en (y + dy, x + dx), déplacements entiers par pixel, bords répliqués."""
    N, H, W = im.shape
    yy = jnp.clip(jnp.arange(H)[:, None] + dy, 0, H - 1)
    xx = jnp.clip(jnp.arange(W)[None] + dx, 0, W - 1)
    return im[jnp.arange(N)[:, None, None], yy, xx]


def _meilleur(ref, im, dy, dx, rayon, cout_depl=0.0015):
    """Déplacement autour de (dy, dx) qui fait le mieux coïncider im avec ref, bloc par bloc.
    Léger coût par pixel de déplacement : sans texture, on préfère ne pas bouger."""
    t = jnp.arange(-rayon, rayon + 1)
    essais = jnp.stack(jnp.meshgrid(t, t, indexing="ij"), -1).reshape(-1, 2)

    def essai(meilleur, e):
        c0, y0, x0 = meilleur
        y, x = dy + e[0], dx + e[1]
        c = _boite(jnp.abs(_lire(im, y, x) - ref)) + cout_depl * (jnp.abs(y) + jnp.abs(x))
        ok = c < c0
        return (jnp.where(ok, c, c0), jnp.where(ok, y, y0), jnp.where(ok, x, x0)), None

    (_, y, x), _ = jax.lax.scan(essai, (jnp.full(ref.shape, jnp.inf), dy, dx), essais)
    return y, x


def deplacements(ref, im):
    """Déplacements (dy, dx) qui superposent im (N, H, W) à ref : recherche à demi-résolution (± 6 pixels),
    puis affinage au pixel près (± 1). Suit aussi les objets qui bougent, pas seulement le cadre."""
    N, H, W = ref.shape
    pair = lambda x: jnp.pad(x, ((0, 0), (0, H % 2), (0, W % 2)), mode="edge")
    demi = lambda x: pair(x).reshape(N, (H + 1) // 2, 2, (W + 1) // 2, 2).mean((2, 4))
    r, i = demi(ref), demi(im)
    zero = jnp.zeros(r.shape, jnp.int32)
    dy, dx = _meilleur(r, i, zero, zero, 3)
    double = lambda d: 2 * d.repeat(2, 1).repeat(2, 2)[:, :H, :W]
    return _meilleur(_boite(ref, 1), _boite(im, 1), double(dy), double(dx), 1)


def recaler(ref, im):
    """Déforme im (N, H, W) pour la superposer à ref."""
    return _lire(im, *deplacements(ref, im))


class RecalCNN(nnx.Module):
    """LumiCNN dont la correction locale voit aussi les images voisines, recalées sur l'image centrale.

        y = gain * image centrale + décalage                       (comme LumiCNN)
        m = médiane de y et des voisines recalées
        sortie = y + correction + poids * (m - y)

    Une saleté n'est que sur une image : la voisine montre ce qu'il y a dessous. Le poids, prédit
    pixel par pixel, permet d'ignorer la médiane là où le recalage échoue (objet caché, coupe).
    Le recalage est un calcul fixe, sans paramètre à apprendre."""

    def __init__(self, n_frames=9, voisines=2, c=1, width=64, depth=8, cachees=32, *, rngs):
        assert c == 1, "RecalCNN travaille en niveaux de gris"
        assert n_frames % 2 == 1 and 1 <= voisines <= n_frames // 2
        self.config = nnx.static(dict(type="recal", n_frames=n_frames, voisines=voisines, c=c,
                                      width=width, depth=depth, cachees=cachees))
        self.n_frames, self.voisines = n_frames, voisines
        self.lumi = LumiCNN(n_frames, c, width, depth, cachees, rngs=rngs)      # luminosite()
        # Entrées : y, écart à y de chaque voisine recalée, écart de la médiane
        self.lumi.local = None
        self.inp = nnx.Conv(2 + 2 * voisines, width, (3, 3), padding="SAME", rngs=rngs)
        self.mid = nnx.List([nnx.Conv(width, width, (3, 3), padding="SAME", rngs=rngs)
                             for _ in range(depth - 2)])
        self.out = nnx.Conv(width, 2, (3, 3), padding="SAME",
                            kernel_init=nnx.initializers.zeros, rngs=rngs)

    def __call__(self, x):                                     # x : (B, T, H, W, 1), T >= n_frames
        k, m, v = self.n_frames // 2, x.shape[1] // 2, self.voisines
        x = x[:, m - k:m + k + 1]
        gain, dec = self.lumi.luminosite(x)
        y = gain[:, None, None] * x[:, k, ..., 0] + dec[:, None, None]
        B, H, W = y.shape
        # Voisines ramenées à la luminosité de y, puis recalées ; aucun gradient n'y passe
        ref = jax.lax.stop_gradient(y)
        vo = jnp.concatenate([x[:, k - v:k], x[:, k + 1:k + v + 1]], 1)[..., 0]
        moy = lambda a: a.mean((-2, -1), keepdims=True)
        ect = lambda a: jnp.sqrt(a.var((-2, -1), keepdims=True) + 1e-6)
        rap = jnp.clip(ect(ref)[:, None] / ect(vo), 0.5, 2.0)              # coupe : pas d'excès
        vo = (vo - moy(vo)) * rap + moy(ref)[:, None]
        vo = recaler(jnp.repeat(ref, 2 * v, 0), vo.reshape(-1, H, W)).reshape(B, 2 * v, H, W)
        vo = jax.lax.stop_gradient(vo)
        med = jnp.median(jnp.concatenate([ref[:, None], vo], 1), 1)
        ecart = (med - ref)[..., None]
        h = jnp.concatenate([y[..., None], (vo - ref[:, None]).transpose(0, 2, 3, 1), ecart], -1)
        h = nnx.relu(self.inp(h))
        for conv in self.mid:
            h = nnx.relu(conv(h))
        s = self.out(h)
        return y[..., None] + s[..., :1] + s[..., 1:] * ecart

    def partir_de(self, lumi):
        """Reprend les poids d'un LumiCNN de même taille : au départ, les deux sorties sont égales."""
        a, b = lumi.config, self.config
        assert all(a[n] == b[n] for n in ("n_frames", "width", "depth", "cachees")), "tailles différentes"
        self.lumi.lum1, self.lumi.lum2 = lumi.lum1, lumi.lum2
        inp, out = lumi.local.inp, lumi.local.out
        self.inp.kernel[...] = jnp.zeros_like(self.inp.kernel[...]).at[:, :, :1].set(inp.kernel[...])
        self.inp.bias[...] = inp.bias[...]
        for c, d in zip(self.mid, lumi.local.mid):
            c.kernel[...], c.bias[...] = d.kernel[...], d.bias[...]
        self.out.kernel[...] = jnp.zeros_like(self.out.kernel[...]).at[..., :1].set(out.kernel[...])
        self.out.bias[...] = jnp.zeros_like(self.out.bias[...]).at[:1].set(out.bias[...])


MODELES = {"stack": StackCNN, "lumi": LumiCNN, "recal": RecalCNN}


def nb_parametres(model):
    return sum(p.size for p in jax.tree.leaves(nnx.state(model, nnx.Param)))


# --- Sauvegarde : poids et configuration dans un seul .npz --------------------
def sauver(chemin, model):
    poids = jax.tree.leaves(nnx.state(model, nnx.Param))
    np.savez(chemin, config=json.dumps(dict(model.config)),
             **{f"p{i:03d}": np.asarray(p) for i, p in enumerate(poids)})


def charger(chemin):
    with np.load(chemin) as f:
        config = json.loads(str(f["config"]))                  # sans « type » : StackCNN
        model = MODELES[config.pop("type", "stack")](**config, rngs=nnx.Rngs(0))
        poids = [jnp.asarray(f[n]) for n in sorted(f.files) if n != "config"]
    structure = jax.tree.structure(nnx.state(model, nnx.Param))
    nnx.update(model, jax.tree.unflatten(structure, poids))
    return model


if __name__ == "__main__":
    x = jax.random.uniform(jax.random.PRNGKey(0), (2, 9, 64, 64, 1))
    for n in (1, 5, 9):
        m = StackCNN(n_frames=n, rngs=nnx.Rngs(0))
        y = m(x)
        assert y.shape == (2, 64, 64, 1) and jnp.allclose(y, x[:, 4])
        print(f"StackCNN {n} image(s) : {nb_parametres(m)} paramètres, sortie {y.shape}")
    m = LumiCNN(rngs=nnx.Rngs(0))
    y = m(x)
    assert y.shape == (2, 64, 64, 1) and jnp.allclose(y, x[:, 4], atol=1e-6)
    print(f"LumiCNN 9 images : {nb_parametres(m)} paramètres, sortie {y.shape}")
