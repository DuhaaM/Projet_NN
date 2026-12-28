
**PSNR (dB)** — test, image centrale, fenêtre de 5 images

| Méthode | Poussières | Grain | Scintillement | Rayures | Tremblement | Flou | Tous défauts | Temps / image (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Entrée vieillie | 33.25 | 24.66 | 27.66 | 29.69 | 26.39 | 38.49 | 23.08 | 0.041 |
| Filtre gaussien (σ=0.75) | 29.42 | 26.07 | 25.29 | 28.32 | 26.29 | 30.43 | 23.57 | 0.036 |
| Médiane temporelle (5 images) | 34.93 | 28.19 | 28.22 | 28.26 | 26.13 | 32.90 | 25.41 | 0.139 |
| ACP de patchs 8×8 (k=8) | 27.82 | 25.67 | 24.38 | 27.18 | 26.02 | 29.08 | 23.40 | 4.863 |

**SSIM** — test, image centrale, fenêtre de 5 images

| Méthode | Poussières | Grain | Scintillement | Rayures | Tremblement | Flou | Tous défauts | Temps / image (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Entrée vieillie | 0.957 | 0.414 | 0.952 | 0.880 | 0.912 | 0.981 | 0.571 | 0.041 |
| Filtre gaussien (σ=0.75) | 0.941 | 0.556 | 0.928 | 0.877 | 0.916 | 0.959 | 0.663 | 0.036 |
| Médiane temporelle (5 images) | 0.986 | 0.623 | 0.954 | 0.870 | 0.916 | 0.973 | 0.697 | 0.139 |
| ACP de patchs 8×8 (k=8) | 0.910 | 0.603 | 0.899 | 0.854 | 0.905 | 0.940 | 0.682 | 4.863 |
