
**PSNR (dB)** — test (153 fenêtres de 9 images), image centrale

| Méthode | Poussières | Grain | Scintillement | Rayures | Tremblement | Flou | Tous défauts | Paramètres | Temps / image (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Entrée vieillie | 28.78 | 23.22 | 24.65 | 37.50 | 50.00 | 38.48 | 22.90 | — | 0.71 |
| Filtre gaussien (σ=0.5) | 29.10 | 24.24 | 24.23 | 34.88 | 38.14 | 33.08 | 23.35 | — | 1.18 |
| Médiane temporelle (3 images) | 25.62 | 22.63 | 22.72 | 25.43 | 25.59 | 25.47 | 22.34 | — | 2.03 |
| ACP de patchs 8×8 (k=32) | 28.62 | 23.30 | 24.21 | 34.52 | 38.07 | 33.72 | 22.90 | 2112 | 145.39 |
| CNN 1 image | 33.48 | 27.43 | 24.70 | 34.80 | 35.17 | 31.71 | 25.67 | 222785 | 234.46 |
| CNN 9 images | 30.13 | 26.60 | 27.45 | 31.07 | 31.06 | 29.29 | 26.37 | 227393 | 238.75 |
| CNN lumi 9img mixte | 37.48 | 27.61 | 30.15 | 41.63 | 44.24 | 35.88 | 27.43 | 223459 | 235.92 |
| **Gain 9 images − 1 image** | -3.35 | -0.83 | +2.75 | -3.73 | -4.12 | -2.43 | +0.71 | | |

**SSIM** — test (153 fenêtres de 9 images), image centrale

| Méthode | Poussières | Grain | Scintillement | Rayures | Tremblement | Flou | Tous défauts | Paramètres | Temps / image (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Entrée vieillie | 0.958 | 0.534 | 0.960 | 0.986 | 1.000 | 0.946 | 0.669 | — | 0.71 |
| Filtre gaussien (σ=0.5) | 0.945 | 0.573 | 0.944 | 0.972 | 0.984 | 0.924 | 0.693 | — | 1.18 |
| Médiane temporelle (3 images) | 0.789 | 0.488 | 0.735 | 0.786 | 0.790 | 0.771 | 0.580 | — | 2.03 |
| ACP de patchs 8×8 (k=32) | 0.940 | 0.531 | 0.941 | 0.967 | 0.981 | 0.933 | 0.662 | 2112 | 145.39 |
| CNN 1 image | 0.958 | 0.779 | 0.940 | 0.971 | 0.973 | 0.912 | 0.819 | 222785 | 234.46 |
| CNN 9 images | 0.919 | 0.742 | 0.920 | 0.937 | 0.937 | 0.881 | 0.790 | 227393 | 238.75 |
| CNN lumi 9img mixte | 0.984 | 0.791 | 0.985 | 0.994 | 0.997 | 0.937 | 0.836 | 223459 | 235.92 |
