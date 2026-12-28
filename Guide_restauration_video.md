# Guide — Restauration de vieux films avec JAX / Flax NNX / Optax

Dec 4, 2026 · @Mattis

## Objectif et vue d'ensemble

L'objectif : entraîner un réseau convolutionnel qui restaure de vieux films. Il prend une courte séquence d'images abîmées et rend l'image centrale restaurée. Les défauts visés sont ceux d'une vieille pellicule : poussières et taches, grain, scintillement de la luminosité, rayures verticales et tremblement de l'image. Tout se fait avec les outils du cours : **jax**, **Flax NNX** et **Optax**.

Un vieux film n'a pas de version propre à laquelle se comparer. On entraîne donc le réseau sur des vidéos propres **vieillies artificiellement** par la fonction `degrade_film` (fichier `degrade_film.py`), puis on l'applique à de vrais films anciens. Le débruitage gaussien simple sert seulement d'étape de mise au point, pour valider toute la chaîne avant de passer aux défauts de pellicule.

Le projet ne demande aucune notion hors du cours, il en combine plusieurs chapitres :

| Notion | Référence (cours\_machines.pdf) | Rôle dans le projet |
| --- | --- | --- |
| Couche convolutionnelle, partage des poids | Déf. 2.7 | brique de base, étendue en 2D/3D |
| Réseau convolutionnel (CNN), pooling | Déf. 2.8 | architecture principale |
| Encodeur-décodeur, autoencodeur | §2.5, Déf. 2.11, éq. (2.18) | U-Net, perte de reconstruction |
| Autoencodeur linéaire et SVD | Ex. 2.6, Ex. 1.3 | référence linéaire (ACP de patchs) |
| Attention | §2.4.2, §9.5 | extension temporelle |
| Données train / validation / test | §4.3 | protocole expérimental |
| Mini-lots, Adam, différentiation automatique | §4.4.5–4.4.7 | entraînement |
| Choix de la perte en régression | §7.1 | L2, L1, Huber |
| Conditionnement, robustesse | §11.5 | analyse : écart entre défauts simulés et réels |

Rythme conseillé : on reste en niveaux de gris (C = 1), comme la plupart des vieux films. On commence par un prototype sur des images de 64×64, puis on augmente la taille, la longueur de la fenêtre temporelle et la complexité du modèle.

```text
Boucle d'apprentissage : vieillir, restaurer, comparer, corriger

 Vidéo propre  ──►  Vieillissement  ──►  Réseau Φ(·; p)  ──►  Sortie x̂_t   ──►  Perte ℓ
 patchs T×64×64     degrade_film         CNN, U-Net            image centrale     x̂_t contre x_t
                                             ▲                                       │
                                             └──── gradient, Adam : mise à jour de p ─┘
```

Le vieillissement est appliqué à la volée : à chaque mini-lot, le réseau voit un nouveau tirage de défauts sur les mêmes vidéos propres.

## Étape 1 — Environnement et outils

On garde les versions testées du cours (`requirements.txt`) et on ajoute seulement de quoi lire les vidéos et mesurer la qualité.

```bash
pip install jax==0.11.1 flax==0.12.9 optax==0.2.8 matplotlib scikit-learn scipy==1.18.1
pip install imageio imageio-ffmpeg scikit-image tqdm
# GPU NVIDIA (optionnel) : pip install "jax[cuda12]"
```

| Outil | Usage dans le projet |
| --- | --- |
| `jax`, `jax.numpy` | tenseurs, `jax.random` pour les défauts simulés, `jax.lax.conv_general_dilated` si l'on veut coder la convolution à la main |
| `flax.nnx` | `nnx.Module`, `nnx.Conv` (noyaux 2D ou 3D), `nnx.ConvTranspose`, `nnx.relu`, `nnx.jit`, `nnx.value_and_grad` |
| `optax` | `optax.adam` / `optax.adamw`, `optax.cosine_decay_schedule`, `optax.clip_by_global_norm` |
| `imageio` + `imageio-ffmpeg` | lecture et écriture des fichiers `.mp4` |
| `scikit-image` | PSNR et SSIM de référence pour vérifier vos propres fonctions |
| `degrade_film.py` | simulateur de vieille pellicule, appliqué aux vidéos propres |

Les notebooks du cours n'utilisent que `nnx.Linear`. Avant de commencer, il vaut la peine de refaire le CNN de MNIST (Ex. 6.2, notebook `02_mnist_affine_mlp_cnn`) avec `nnx.Conv`, pour prendre en main la convention de format.

**Convention à retenir** : Flax travaille en *canaux en dernier*. Un lot de vidéos a la forme `(B, T, H, W, C)` : B séquences, T images, H×W pixels, C canaux (1 en niveaux de gris).

## Étape 2 — Formulation mathématique

La restauration est un problème de régression supervisée : on apprend l'inverse approché d'un opérateur de vieillissement que l'on sait simuler.

Une vidéo propre est x = (x\_1, …, x\_N), avec x\_t dans R^{H×W}. La fonction `degrade_film` produit sa version vieillie :

```latex
\tilde{x}_t = \mathcal{T}_{s_t}\Big( M_t \odot v_t + (1 - M_t) \odot \big( a_t\, x_t + b_t + \gamma\, g(x_t) \odot n_t \big) \Big)
```

- a\_t et b\_t : gain et décalage de luminosité tirés pour chaque image (**scintillement**) ;
- n\_t : bruit gaussien lissé spatialement, nouveau à chaque image, modulé par l'intensité g(x\_t) (**grain**) ;
- M\_t : masque des **poussières** (tirées indépendamment à chaque image) et des **rayures** (persistantes d'une image à l'autre), remplies par la valeur v\_t ;
- 𝒯\_{s\_t} : translation de quelques pixels (**tremblement**).

La machine reçoit une fenêtre de 2k+1 images vieillies et prédit l'image centrale propre :

```latex
\Phi(\cdot\,; p) : \mathbb{R}^{(2k+1)\times H \times W \times C} \to \mathbb{R}^{H \times W \times C}, \qquad \Phi(\tilde{x}_{t-k}, \dots, \tilde{x}_{t+k}; p) \approx x_t
```

Les paramètres minimisent le risque empirique sur l'ensemble D des couples (fenêtre vieillie, image propre) :

```latex
L(p) = \frac{1}{|D|} \sum_{(\tilde{x}, x) \in D} \ell\big(x_t - \Phi(\tilde{x}_{t-k:t+k}; p)\big)
```

Avec ℓ = ½‖·‖², c'est exactement la perte de l'autoencodeur (2.18), à ceci près que l'entrée est dégradée : on parle d'**autoencodeur débruiteur**. Dans le cas de mise au point, l'opérateur se réduit à x̃\_t = x\_t + σ ε\_t avec ε\_t gaussien.

**Paramétrisation résiduelle (recommandée)** : on écrit Φ = x̃\_t + R(x̃; p). Le réseau R n'apprend que la correction, ce qui accélère nettement la convergence. La cible reste l'image propre non translatée : le réseau doit donc aussi compenser le tremblement de l'image centrale.

**Pourquoi plusieurs images** : chaque défaut a un comportement temporel différent, et c'est ce qui justifie l'approche multi-images.

| Défaut | Comportement temporel | Conséquence pour le modèle |
| --- | --- | --- |
| Poussières, taches | une seule image | cas idéal : la voisine montre ce qu'il y a dessous |
| Grain | change à chaque image, corrélé spatialement, dépend de l'intensité | moyenner m images alignées divise sa variance par m ; un débruiteur gaussien le traite mal |
| Scintillement (flicker) | luminosité qui varie d'une image à l'autre | les voisines donnent la luminosité de référence ; fenêtre plus longue (10 à 20 images) ou modèle récurrent |
| Rayures verticales | persistantes sur des dizaines d'images | les voisines n'aident pas : il faut reconstruire à partir du contexte spatial, c'est le cas le plus difficile |
| Tremblement (gate weave) | translation de quelques pixels par image | alignement implicite par le réseau ou explicite avant lui |
| Couleurs passées, contraste | lent et global | correction par image ou étape séparée (non simulé par `degrade_film`) |

## Étape 3 — Données et vieillissement

Les couples d'entraînement se fabriquent soi-même : on part de vidéos propres et on les vieillit. Aucune annotation n'est nécessaire.

**3.1 Sources de vidéos**

1. **Synthétiques** : formes géométriques ou chiffres MNIST qui se déplacent sur un fond (« Moving MNIST »). On les génère en quelques lignes de jax, ce qui est idéal pour déboguer.
2. **Vidéos modernes converties en gris** : REDS ou DAVIS (quelques centaines de séquences) pour l'entraînement, Vid4 pour le test, ou quelques clips de téléphone.
3. **Vrais films anciens** du domaine public (archive.org, Prelinger Archives) : ils n'ont pas de version propre et servent **uniquement au test qualitatif**.

**3.2 Prétraitement**

- Lire avec `imageio.v3.imread("clip.mp4", plugin="pyav")`, qui renvoie un tableau `(T, H, W, 3)` en `uint8`.
- Convertir en `float32` dans \[0, 1\], puis en niveaux de gris avec une moyenne pondérée des canaux.
- Réduire la résolution, par exemple à 128×128, et découper des **patchs spatio-temporels** aléatoires de taille `(T, 64, 64, 1)`, avec T = 5 pour commencer puis 9 à 15.
- Augmenter les données par retournements, rotations de 90° et inversion du sens du temps.

**3.3 Vieillissement**, appliqué à la volée à chaque mini-lot avec `jax.random` :

| Étape | Dégradation | Paramètre de `degrade_film` | Valeur par défaut |
| --- | --- | --- | --- |
| Mise au point | bruit gaussien x + σ·ε | (fonction `degrade`) | σ dans \[5, 50\]/255 |
| 1 | scintillement : gain et décalage par image | `flicker` | 0,08 |
| 2 | grain corrélé, plus fort dans les tons moyens | `grain` | 0,06 |
| 3 | poussières noires ou blanches, indépendantes par image | `p_dust` | 4·10⁻⁴ par pixel |
| 4 | rayure verticale persistante avec dérive | `p_scratch` | 0,5 par séquence |
| 5 | tremblement : translation entière par image | `max_shift` | 2 pixels |

**Faire varier les paramètres au hasard à chaque lot**, plutôt que de les fixer. Le modèle apprend ainsi à traiter des films plus ou moins abîmés, ce qui limite l'écart entre défauts simulés et réels (voir 3.5).

**3.4 Découpage** (§4.3) : on sépare par **séquence** entière, jamais par image. Des images voisines d'une même vidéo sont presque identiques : les mélanger entre apprentissage et test fausse l'évaluation. Répartition indicative : 80 % apprentissage, 10 % validation, 10 % test.

**3.5 Limite principale : l'écart entre le simulé et le réel.** Le modèle n'enlève que les défauts que le simulateur sait produire. Il faut comparer régulièrement le rendu de `degrade_film` à de vraies images de films anciens (taille des poussières, aspect du grain, amplitude du scintillement) et ajuster le simulateur en conséquence.

## Étape 4 — Architectures

On progresse en quatre niveaux. On ne passe au suivant que si le précédent fonctionne et que son score de validation est noté.

| Niveau | Modèle | Idée | Lien au cours |
| --- | --- | --- | --- |
| 0 | Références sans apprentissage | médiane temporelle (classique contre les poussières), filtre gaussien, ACP de patchs | Ex. 1.3, Ex. 2.6 |
| 1 | CNN « images empilées » | les 2k+1 images concaténées en canaux, convolutions 2D, sortie résiduelle | Déf. 2.7, 2.8 |
| 2 | U-Net 2D multi-images | encodeur-décodeur à 2 ou 3 échelles avec connexions de saut | §2.5 |
| 3 | Convolutions 3D ou attention temporelle | noyaux `(3, 3, 3)` en (t, h, w), ou attention entre les images à chaque pixel, sur une fenêtre de 9 à 15 images | Déf. 2.7 étendue, §2.4.2 |

**Niveau 1 : CNN à images empilées (style DnCNN).** Environ 8 couches de 64 canaux, noyaux 3×3, padding `SAME`, activation ReLU.

```python
import jax.numpy as jnp
from flax import nnx

class StackCNN(nnx.Module):
    def __init__(self, n_frames=5, c=1, width=64, depth=8, *, rngs):
        self.n, self.c = n_frames, c
        self.inp = nnx.Conv(n_frames * c, width, (3, 3), padding="SAME", rngs=rngs)
        self.mid = [nnx.Conv(width, width, (3, 3), padding="SAME", rngs=rngs)
                    for _ in range(depth - 2)]
        self.out = nnx.Conv(width, c, (3, 3), padding="SAME", rngs=rngs)

    def __call__(self, x):                 # x : (B, T, H, W, C)
        B, T, H, W, C = x.shape
        center = x[:, T // 2]              # (B, H, W, C)
        h = x.transpose(0, 2, 3, 1, 4).reshape(B, H, W, T * C)
        h = nnx.relu(self.inp(h))
        for conv in self.mid:
            h = nnx.relu(conv(h))
        return center + self.out(h)        # sortie résiduelle
```

**Niveau 2 : U-Net.** L'encodeur sous-échantillonne avec des convolutions de pas 2 (`strides=2`). Le décodeur ré-échantillonne avec `nnx.ConvTranspose(..., strides=2)`. Les connexions de saut concatènent les caractéristiques de même résolution. Avec 3 échelles, H et W doivent être divisibles par 4. Le champ récepteur plus large aide à reconstruire sous les rayures, que les images voisines ne montrent pas.

**Niveau 3 : traitement temporel explicite.**

- `nnx.Conv(c_in, c_out, (3, 3, 3), padding="SAME")` appliqué à `(B, T, H, W, C)` fait une convolution 3D : le temps devient une dimension spatiale de plus.
- Attention temporelle : on calcule des caractéristiques par image, puis à chaque position (h, w) une attention sur les T images, l'image centrale servant de requête. Le modèle apprend ainsi quelles images voisines sont fiables : pas celle qui porte une poussière, ni celle qui a trop bougé.
- Fenêtre de 9 à 15 images, pour estimer la luminosité de référence contre le scintillement.

**Sortie masque (optionnelle).** Une deuxième tête prédit, pour chaque pixel, la probabilité qu'il soit couvert par une poussière ou une rayure. `degrade_film` connaît ce masque : il suffit de le renvoyer en plus de l'image vieillie. On l'entraîne avec une entropie croisée binaire, et l'on ne corrige que les zones masquées, ce qui préserve les détails ailleurs.

Pour chaque modèle, on compte les paramètres et on compare à un MLP dense de même entrée (Ex. 2.5, question 6 b). C'est un bon paragraphe pour le rapport.

## Étape 5 — Apprentissage

La boucle reprend celle des notebooks : `nnx.Optimizer`, `nnx.value_and_grad` et `nnx.jit`. La seule différence est que les entrées sont vieillies à la volée, avec des paramètres de vieillissement tirés au hasard à chaque lot.

```python
import jax, optax
from flax import nnx
from degrade_film import degrade_film

def degrade(key, x, smin=5/255, smax=50/255):       # mise au point : bruit gaussien seul
    k1, k2 = jax.random.split(key)
    sigma = jax.random.uniform(k1, (x.shape[0], 1, 1, 1, 1), minval=smin, maxval=smax)
    return x + sigma * jax.random.normal(k2, x.shape)

def random_film(key, x):                            # vieillissement, intensités tirées au hasard
    k = jax.random.split(key, 4)
    return degrade_film(k[0], x,
                        p_dust=jax.random.uniform(k[1], minval=0.0, maxval=1e-3),
                        grain=jax.random.uniform(k[2], minval=0.0, maxval=0.1),
                        flicker=jax.random.uniform(k[3], minval=0.0, maxval=0.15))

def loss_fn(model, noisy, clean):
    pred = model(noisy)
    target = clean[:, clean.shape[1] // 2]
    return jnp.mean(jnp.abs(pred - target))     # L1 ; ou jnp.mean((pred - target)**2)

@nnx.jit
def train_step(model, opt, key, clean):
    noisy = random_film(key, clean)          # degrade(key, clean) pendant la mise au point
    loss, grads = nnx.value_and_grad(loss_fn)(model, noisy, clean)
    opt.update(grads)        # selon la version : opt.update(model, grads)
    return loss

model = StackCNN(n_frames=9, rngs=nnx.Rngs(0))
sched = optax.cosine_decay_schedule(1e-3, decay_steps=20_000)
tx = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(sched))
opt = nnx.Optimizer(model, tx)   # selon la version : wrt=nnx.Param
```

La signature de `nnx.Optimizer` a changé selon les versions de Flax : recopiez celle du notebook `03_flax_nnx` du cours.

**Choix et réglages**

| Élément | Valeur de départ | Remarque |
| --- | --- | --- |
| Perte | L1 ou Huber | L2 donne des images plus floues ; comparer (§7.1) |
| Optimiseur | Adam, lr = 1e-3, décroissance cosinus | §4.4.6 |
| Fenêtre | 5 images, puis 9 à 15 | plus longue pour le scintillement |
| Taille de lot | 8 à 32 patchs `(T, 64, 64, 1)` | à ajuster selon la mémoire et T |
| Durée | 10 000 à 50 000 itérations | un CPU suffit pour le niveau 1 en 64×64 |
| Validation | PSNR toutes les 1 000 itérations | garder le meilleur modèle |

**Points de vigilance**

- Vérifier d'abord que le modèle **surapprend un seul mini-lot** : la perte doit tendre vers 0. Sinon, il y a un bug.
- Valider la chaîne avec le bruit gaussien seul avant de passer à `degrade_film` : si le gaussien ne marche pas, les défauts de pellicule ne marcheront pas non plus.
- `nnx.jit` recompile à chaque nouvelle forme d'entrée : garder des patchs de taille fixe.
- Tracer les courbes d'apprentissage et de validation (perte et PSNR).
- Sauvegarder l'état avec `nnx.state(model)` et `orbax` ou `pickle`.

## Étape 6 — Évaluation

Un résultat n'a de sens que comparé aux références du niveau 0. L'évaluation se fait à deux niveaux : chiffrée sur des vidéos vieillies artificiellement, visuelle sur de vrais films.

**Métriques sur les données vieillies artificiellement**

```latex
\mathrm{PSNR}(x, \hat{x}) = 10 \log_{10} \frac{1}{\mathrm{MSE}(x, \hat{x})} \quad \text{(dB, images dans } [0,1])
```

- **PSNR** : simple et standard. +1 dB correspond à une erreur quadratique réduite d'environ 20 %.
- **SSIM** : plus proche de la perception, via `skimage.metrics.structural_similarity`.
- **Score par type de défaut** : on n'active qu'un défaut à la fois en mettant les autres paramètres de `degrade_film` à 0 (`p_dust=0`, `grain=0`, `flicker=0`, `p_scratch=0`, `max_shift=0`).
- **Cohérence temporelle** : écart moyen |ŷ\_t − ŷ\_{t−1}| comparé à |x\_t − x\_{t−1}|. Cela détecte le scintillement, qu'une métrique image par image ne voit pas.

**Mesures sur les vrais films** (sans référence propre) :

- **Scintillement résiduel** : variance, au cours du temps, de la luminosité moyenne de chaque image, avant et après restauration.
- **Comparaisons visuelles** avant / après sur quelques extraits choisis pour leurs défauts.

**Tableau de résultats à remplir** (PSNR moyen sur le jeu de test vieilli, en dB) :

| Méthode | Poussières | Grain | Scintillement | Rayures | Tremblement | Tous défauts | Paramètres | Temps / image |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Entrée vieillie |  |  |  |  |  |  | — | — |
| Filtre gaussien |  |  |  |  |  |  | — |  |
| Médiane temporelle |  |  |  |  |  |  | — |  |
| ACP de patchs (Ex. 2.6) |  |  |  |  |  |  |  |  |
| CNN 1 image |  |  |  |  |  |  |  |  |
| CNN 9 images empilées |  |  |  |  |  |  |  |  |
| U-Net 9 images |  |  |  |  |  |  |  |  |
| Conv 3D / attention |  |  |  |  |  |  |  |  |

La ligne **CNN 1 image** contre **CNN 9 images** est l'expérience clé : elle mesure le gain apporté par l'information temporelle. On s'attend à un gain fort sur les poussières et le scintillement, faible sur les rayures.

**Visualisations à inclure** : triplets vieilli / restauré / propre, cartes d'erreur |x − ŷ|, PSNR en fonction de l'intensité de chaque défaut (y compris au-delà de l'intervalle d'apprentissage), et extraits d'un vrai film avant / après.

## Étape 7 — Restauration d'un vrai film

Une fois entraîné, le modèle restaure un film entier par **fenêtre glissante** : pour chaque t, on lui donne les images t−k à t+k et il produit l'image restaurée t.

```python
import imageio.v3 as iio

vid = iio.imread("vieux_film.mp4", plugin="pyav").astype("float32") / 255     # (N, H, W, 3)
vid = (vid @ jnp.array([0.299, 0.587, 0.114]))[..., None]                     # gris : (N, H, W, 1)
k = 4                                                                          # fenêtre de 9 images
padded = jnp.concatenate([vid[k:0:-1], vid, vid[-2:-k-2:-1]])  # reflet aux bords temporels

@nnx.jit
def restore_one(model, window):        # window : (1, 2k+1, H, W, C)
    return model(window)[0]

out = [restore_one(model, padded[None, t:t + 2*k + 1]) for t in range(len(vid))]
out = (jnp.clip(jnp.stack(out), 0, 1) * 255).astype("uint8")
iio.imwrite("film_restaure.mp4", jnp.repeat(out, 3, axis=-1), fps=24)
```

- **Bords** : on prolonge la vidéo par reflet au début et à la fin, et l'on fait de même dans l'espace, comme pour le padding de la Déf. 2.7.
- **Format des vieux films** : cadence souvent de 16 à 24 images par seconde, bandes noires sur les bords, résolution variable. On recadre et on réduit la résolution à une échelle proche de celle de l'apprentissage, pour que la taille des poussières et du grain corresponde.
- **Grandes résolutions** : un réseau entièrement convolutionnel s'applique à toute taille d'image. Si la mémoire manque, on traite par tuiles qui se recouvrent, puis on recolle avec une pondération.
- **Vitesse** : regrouper plusieurs fenêtres dans un lot, ou utiliser `jax.vmap`, et mesurer le temps par image.

## Étape 8 — Extensions et pistes d'analyse

Ces pistes rapprochent le projet de l'esprit du cours : on comprend le modèle, on ne se contente pas de le faire tourner.

**Analyses liées au cours**

- **Lien avec l'ACP** (Ex. 2.6) : un autoencodeur linéaire sur des patchs 8×8 retrouve l'ACP. On compare le PSNR de cette solution linéaire optimale à celui du CNN non linéaire.
- **Équivariance** (Ex. 2.5) : on vérifie numériquement que translater l'entrée translate la sortie, et l'on discute du rôle du padding.
- **Sensibilité** (§11.2) : on calcule la jacobienne ∂Φ/∂x̃\_{t+j} au pixel central avec `jax.jacrev`. Elle montre le poids donné à chaque image voisine, c'est-à-dire le champ récepteur spatio-temporel effectif. On la compare sur un pixel couvert par une poussière et sur un pixel couvert par une rayure.
- **Robustesse** (§11.5) : PSNR quand l'intensité des défauts dépasse celle vue à l'apprentissage, et comportement sur de vrais films, dont les défauts sortent de la distribution simulée.
- **Comparaison des pertes** (§7.1) : L2, L1 et Huber, avec leur effet sur le flou, sur les contours et sur le grain résiduel.

**Extensions de la tâche**

- **Images manquantes ou très abîmées** : entrée (x\_{t−1}, x\_{t+1}), cible x\_t. Le même code s'applique en changeant seulement la dégradation.
- **Apprentissage auto-supervisé** (Noise2Noise) : un vieux film n'a pas de version propre, mais on peut apprendre à prédire une image à partir de ses voisines, elles aussi abîmées. Avec un défaut centré et indépendant d'une image à l'autre (grain, poussières), l'espérance de la perte L2 a le même minimiseur. Cela permet d'affiner le modèle directement sur de vrais films.
- **Alignement explicite** : estimer le mouvement (flot optique) et recaler les voisines avant de les donner au réseau. Cela traite le tremblement et le mouvement de la scène, mais c'est plus lourd à mettre en œuvre.
- **Super-résolution** : entrée sous-échantillonnée d'un facteur 2, puis `jax.image.resize` ou une couche de réarrangement de pixels en sortie.
- **Films en couleur passés** : passer à C = 3 et ajouter au simulateur une dérive lente des couleurs et une perte de contraste.

## Calendrier indicatif et checklist

Ce découpage en 6 semaines suppose quelques heures par semaine. Les semaines 1 à 4 constituent déjà un projet complet ; la semaine 5 est un bonus.

**Semaine 1 — Prise en main**

- [x] Installer l'environnement et ajouter `imageio`, `imageio-ffmpeg`, `scikit-image`
- [x] Refaire le CNN MNIST (Ex. 6.2) avec `nnx.Conv`
- [ ] Générer des vidéos synthétiques (formes ou chiffres en mouvement)

**Semaine 2 — Données, vieillissement et références**

- [ ] Chargeur de patchs `(B, T, 64, 64, 1)` avec augmentations
- [ ] Fonction `degrade` (bruit gaussien) pour la mise au point, puis `degrade_film` avec paramètres aléatoires
- [ ] Comparer visuellement le rendu de `degrade_film` à des images d'un vrai film ancien
- [ ] Fonctions PSNR et SSIM, vérifiées avec `scikit-image`
- [ ] Références : filtre gaussien, médiane temporelle, ACP de patchs

**Semaine 3 — Premier modèle**

- [ ] `StackCNN` : surapprentissage d'un seul lot, puis entraînement sur bruit gaussien
- [ ] Entraînement avec `degrade_film`, score par type de défaut
- [ ] Comparaison CNN 1 image et CNN 9 images

**Semaine 4 — Données réelles et U-Net**

- [ ] Passer à de vraies vidéos modernes vieillies (REDS, DAVIS ou clips personnels)
- [ ] U-Net multi-images et choix de la perte (L1, L2, Huber)
- [ ] Restauration d'un vrai film ancien par fenêtre glissante, en `.mp4`, et mesure du scintillement résiduel

**Semaine 5 — Modèle temporel et analyse (bonus)**

- [ ] Fenêtre longue : convolutions 3D ou attention temporelle
- [ ] Sortie masque des défauts
- [ ] Jacobienne par image voisine, robustesse aux défauts réels

**Semaine 6 — Rapport**

- [ ] Tableau de résultats complet, figures et courbes d'apprentissage
- [ ] Rédaction : formulation, simulateur de défauts, architectures, résultats, limites

**Pièges fréquents** : mélanger des images d'une même vidéo entre apprentissage et test ; oublier la sortie résiduelle ; entraîner avec des paramètres de vieillissement fixes ; n'évaluer que sur des défauts simulés sans regarder un vrai film ; regarder le PSNR sans regarder les images.
