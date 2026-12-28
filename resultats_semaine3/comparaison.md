
**PSNR (dB)** — test (624 fenêtres de 9 images), image centrale

| Méthode | Poussières | Grain | Scintillement | Rayures | Tremblement | Flou | Tous défauts | Paramètres | Temps / image (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Entrée vieillie | 32.24 | 24.67 | 27.11 | 29.34 | 26.40 | 38.15 | 23.40 | — | 0.03 |
| Filtre gaussien (σ=0.75) | 29.11 | 26.08 | 25.06 | 28.23 | 26.33 | 30.36 | 23.72 | — | 0.04 |
| Médiane temporelle (5 images) | 34.80 | 28.12 | 28.19 | 28.02 | 26.08 | 32.89 | 25.47 | — | 0.14 |
| ACP de patchs 8×8 (k=8) | 27.58 | 25.68 | 24.21 | 27.12 | 26.05 | 29.04 | 23.51 | 576 | 4.60 |
| CNN 1 image | 40.97 | 38.38 | 37.91 | 42.07 | 26.21 | 42.21 | 30.87 | 222785 | 9.48 |
| CNN 9 images | 40.02 | 38.59 | 38.86 | 40.37 | 26.42 | 39.74 | 31.39 | 227393 | 9.70 |
| **Gain 9 images − 1 image** | -0.95 | +0.21 | +0.94 | -1.70 | +0.21 | -2.47 | +0.51 | | |

**SSIM** — test (624 fenêtres de 9 images), image centrale

| Méthode | Poussières | Grain | Scintillement | Rayures | Tremblement | Flou | Tous défauts | Paramètres | Temps / image (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Entrée vieillie | 0.954 | 0.411 | 0.947 | 0.874 | 0.915 | 0.981 | 0.623 | — | 0.03 |
| Filtre gaussien (σ=0.75) | 0.939 | 0.555 | 0.924 | 0.873 | 0.918 | 0.959 | 0.705 | — | 0.04 |
| Médiane temporelle (5 images) | 0.987 | 0.621 | 0.954 | 0.864 | 0.918 | 0.974 | 0.732 | — | 0.14 |
| ACP de patchs 8×8 (k=8) | 0.908 | 0.603 | 0.896 | 0.850 | 0.907 | 0.941 | 0.719 | 576 | 4.60 |
| CNN 1 image | 0.994 | 0.991 | 0.995 | 0.997 | 0.905 | 0.997 | 0.955 | 222785 | 9.48 |
| CNN 9 images | 0.992 | 0.992 | 0.995 | 0.995 | 0.916 | 0.995 | 0.960 | 227393 | 9.70 |
