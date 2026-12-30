# PSNR et SSIM sur l'extrait All Is Well

Référence : les images de l'extrait lui-même (déjà un peu abîmées), vieillies par degrade_film.
Image centrale de fenêtres de 9 images, PSNR plafonné à 50 dB. Tremblement : image centrale intacte.


**PSNR (dB), 632 px de large, 12 fenêtres**

| Défaut | Entree vieillie | Filtre gaussien | CNN 1 image | CNN 9 images | LumiCNN + melange |
| --- | --- | --- | --- | --- | --- |
| Poussières | 28.75 | 29.60 | 35.49 | 32.06 | 40.48 |
| Grain | 23.01 | 24.19 | 27.80 | 27.19 | 28.17 |
| Scintillement | 24.66 | 24.54 | 24.71 | 29.17 | 30.68 |
| Rayures | 37.22 | 37.26 | 36.14 | 33.09 | 43.34 |
| Flou | 39.41 | 37.56 | 34.93 | 32.52 | 38.95 |
| Tremblement | 50.00 | 45.28 | 36.98 | 33.59 | 48.22 |
| Tous défauts | 22.72 | 23.26 | 25.33 | 26.86 | 27.13 |

**SSIM, 632 px de large, 12 fenêtres**

| Défaut | Entree vieillie | Filtre gaussien | CNN 1 image | CNN 9 images | LumiCNN + melange |
| --- | --- | --- | --- | --- | --- |
| Poussières | 0.952 | 0.948 | 0.968 | 0.946 | 0.988 |
| Grain | 0.477 | 0.533 | 0.769 | 0.739 | 0.785 |
| Scintillement | 0.979 | 0.969 | 0.962 | 0.953 | 0.991 |
| Rayures | 0.987 | 0.980 | 0.979 | 0.966 | 0.996 |
| Flou | 0.961 | 0.950 | 0.945 | 0.929 | 0.958 |
| Tremblement | 1.000 | 0.992 | 0.983 | 0.969 | 0.999 |
| Tous défauts | 0.682 | 0.719 | 0.841 | 0.824 | 0.849 |

**PSNR (dB), 316 px de large, 24 fenêtres**

| Défaut | Entree vieillie | Filtre gaussien | CNN 1 image | CNN 9 images | LumiCNN + melange |
| --- | --- | --- | --- | --- | --- |
| Poussières | 28.65 | 29.27 | 32.99 | 31.13 | 36.32 |
| Grain | 22.98 | 24.10 | 26.63 | 26.86 | 26.81 |
| Scintillement | 23.09 | 22.92 | 22.93 | 28.56 | 29.47 |
| Rayures | 35.40 | 34.67 | 33.69 | 31.81 | 37.57 |
| Flou | 38.84 | 34.45 | 32.26 | 30.57 | 35.46 |
| Tremblement | 50.00 | 40.81 | 34.54 | 32.03 | 40.42 |
| Tous défauts | 22.86 | 23.26 | 24.90 | 27.00 | 27.01 |

**SSIM, 316 px de large, 24 fenêtres**

| Défaut | Entree vieillie | Filtre gaussien | CNN 1 image | CNN 9 images | LumiCNN + melange |
| --- | --- | --- | --- | --- | --- |
| Poussières | 0.960 | 0.956 | 0.963 | 0.950 | 0.981 |
| Grain | 0.594 | 0.639 | 0.797 | 0.799 | 0.805 |
| Scintillement | 0.969 | 0.960 | 0.946 | 0.950 | 0.982 |
| Rayures | 0.982 | 0.976 | 0.971 | 0.962 | 0.987 |
| Flou | 0.959 | 0.945 | 0.939 | 0.921 | 0.955 |
| Tremblement | 1.000 | 0.992 | 0.977 | 0.961 | 0.993 |
| Tous défauts | 0.770 | 0.794 | 0.866 | 0.866 | 0.878 |

**Original contre vidéo restaurée (288 images, bords de 10 px exclus) : mesure le changement, pas la qualité**

| Comparaison | PSNR (dB) | SSIM |
| --- | --- | --- |
| original plan1 | 23.41 | 0.594 |
| original plan2 | 25.16 | 0.714 |
| original tout | 24.26 | 0.653 |
| stabilise plan1 | 40.82 | 0.978 |
| stabilise plan2 | 40.51 | 0.978 |
| stabilise tout | 40.67 | 0.978 |
