# Résumé du modèle de restauration de vieux films

**En bref :** le modèle est un petit CNN résiduel qui reçoit 9 images abîmées et rend l'image centrale nettoyée. Sur des vidéos synthétiques, il gagne environ **8 dB de PSNR** quand tous les défauts sont mélangés (23,40 → 31,39 dB) et bat nettement les méthodes classiques. Il ne corrige pas le tremblement, et son efficacité sur de vraies vidéos n'a pas encore été mesurée.

## 1. Architecture (`modele.py`, `StackCNN`)

| Élément | Valeur |
| --- | --- |
| Entrée | 9 images en niveaux de gris, empilées en canaux |
| Couches | 8 convolutions 3×3 : entrée, 6 couches de 64 canaux, sortie |
| Activation | ReLU, sauf en sortie |
| Paramètres | 227 393 (222 785 pour la version à 1 image) |
| Champ récepteur | 17×17 pixels |

- **Sortie résiduelle :** `sortie = image centrale + correction`. Le réseau n'apprend que la correction.
- **Dernière couche initialisée à zéro :** au départ, le modèle rend l'image centrale telle quelle.
- **Taille d'image libre :** le réseau est entièrement convolutionnel.

## 2. Apprentissage

1. **Vidéos propres :** 512 séquences synthétiques de 3 disques en mouvement (20 images de 64×64), découpées par séquence entière en 80 % apprentissage, 10 % validation et 10 % test.
2. **Vieillissement à la volée** (`degrade_film.py`) : flou, scintillement, grain, poussières, poils, rayures, tremblement et vignettage. Presque toutes les intensités sont retirées au hasard à chaque lot.
3. **Optimisation :** perte L1, Adam (10⁻³, décroissance cosinus), 10 000 itérations par lots de 16, soit environ 3 h 40 par modèle. Le meilleur modèle en validation est conservé.

Deux contrôles ont validé la chaîne :

- **Surapprentissage d'un seul lot :** le PSNR passe d'environ 20-24 dB à 42-59 dB.
- **Bruit gaussien seul (CNN 5 images) :** le gain est de 10 à 13 dB sur la meilleure référence dans l'intervalle appris. Il reste de 5,4 dB à σ = 100/255, soit deux fois le bruit maximal appris.

## 3. Efficacité

PSNR en dB sur le test (624 fenêtres de 9 images), mesuré sur l'image centrale :

| Défaut | Entrée | Médiane temporelle | CNN 1 image | CNN 9 images |
| --- | --- | --- | --- | --- |
| Poussières | 32,24 | 34,80 | **40,97** | 40,02 |
| Grain | 24,67 | 28,12 | 38,38 | **38,59** |
| Scintillement | 27,11 | 28,19 | 37,91 | **38,86** |
| Rayures | 29,34 | 28,02 | **42,07** | 40,37 |
| Tremblement | 26,40 | 26,08 | 26,21 | **26,42** |
| Flou | 38,15 | 32,89 | **42,21** | 39,74 |
| **Tous défauts** | 23,40 | 25,47 | 30,87 | **31,39** |

Avec tous les défauts, le SSIM passe de 0,623 à **0,960**, contre 0,732 pour la médiane. Le calcul prend environ 9,7 ms par image 64×64.

**Ce qui marche :** le grain, les rayures, les poussières et le scintillement sont très bien corrigés.

**Ce qui marche moins bien :**

- **Tremblement :** le gain est quasi nul (+0,02 dB). La position d'origine est très difficile à retrouver, et un petit décalage suffit à faire chuter le PSNR. C'est probablement ce qui limite le score « tous défauts ».
- **Apport des 9 images :** il est faible (+0,51 dB), et négatif sur les poussières, les rayures et le flou isolés. Le guide prévoyait au contraire un gain fort sur les poussières.
- **Artefacts :** `comparaisons/comparaison_exemples.png` montre par exemple une tache fantôme (3ᵉ ligne).

## 4. Limites de ces résultats

- **Données très simples :** environ 92 % des pixels sont un fond uniforme à 0,2. Le réseau peut apprendre ce fond par cœur, ce qui gonfle sans doute les scores et réduit l'intérêt des images voisines. C'est une interprétation, à vérifier.
- **Une seule graine d'entraînement :** l'écart de 0,51 dB entre 1 et 9 images reste à confirmer.
- **Défauts simulés uniquement :** les défauts de test viennent du même simulateur que ceux de l'apprentissage.
- **Cohérence temporelle non mesurée**, alors qu'elle compte pour une vidéo.

## 5. Prochaines étapes

1. **Réentraîner sur DAVIS.** Les données sont prêtes (90 vidéos de 25 images en 240×427), mais aucun résultat n'existe encore. C'est le test le plus important.
2. **Refaire la comparaison 1 et 9 images** sur ces données, avec 2 ou 3 graines.
3. **Traiter le tremblement à part**, par recalage des images ou avec un PSNR calculé après alignement.
4. **Passer au U-Net**, dont le champ récepteur est plus large.

## Utilisation

Depuis le dossier `Projet` :

```bash
.venv/bin/python restaurer_video.py ma_video.mp4 --comparer
```

En couleur, seule la luminance est restaurée, et le son est perdu.
