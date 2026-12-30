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


MODELES = {"stack": StackCNN, "lumi": LumiCNN}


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
