# 206-C: corruption benchmark and real smartphone photographs for conformal allergen alerts

Code and photograph list for the congress paper

> Bacacı, M. E., & Takgil, B. (2026). *Dağılım kayması koşullarında konformal tahmin tabanlı alerjen uyarı sistemlerinin güvenilirliği: Görüntü bozulmaları ve gerçek dünya fotoğrafları üzerine bir inceleme.* 19. Uluslararası Mühendislik, Mimarlık ve Tasarım Kongresi (MMT 2026).

The paper tests how the per-allergen conformal thresholds of a food-image allergen alert system behave under image corruptions and on real smartphone photographs, and compares four ways of setting the thresholds (M0 clean, M1 clean + corrupted, M2 worst case, M3 labelled real photographs).

## Contents

| File | Purpose |
|---|---|
| `bozulmalar.py` | 206-C corruptions: 12 types in 5 families (noise, blur, digital, photometric, geometric), 5 severities, applied to the 224 × 224 centre crop. Deterministic: the random state is derived from image, type and severity. |
| `calistir_eski_pc.py` | Inference (GPU): stratified samples of the validation and test sets (target 6 000 + 6 000), logits of the deployed classifier for the clean and the 60 corrupted conditions, logits of the Commons photographs, and the label-check page. |
| `analiz.py` | Analysis (CPU): thresholds M0–M3, leave-one-family-out evaluation, false-negative rates with Wilson intervals, paired bootstrap, tables and figure. |
| `data/commons_photos_544.csv` | The 544 Wikimedia Commons smartphone photographs used in the paper (104 classes; 384 Food-101, 160 Turkish): class, file title, URL, author, licence, camera make and model. |

## Requirements and layout

The classifier (MaxViT-T), the allergen database and the `foodallergen` package come from the main repository
[esadbacaci/food-allergen-recognition](https://github.com/esadbacaci/food-allergen-recognition) (trained weights in its release).
The scripts expect the following layout (folder names as used in the paper's project):

```
project/
├── 02_kod/            clone of food-allergen-recognition
├── 01_veri/           dataset images and dis_test/ (Commons photographs, downloaded from the URLs in data/)
└── 12_bildiri_206c/   this repository
```

```
python 12_bildiri_206c/calistir_eski_pc.py --deneme   # short check
python 12_bildiri_206c/calistir_eski_pc.py            # full inference (one night on a single GPU)
python 12_bildiri_206c/analiz.py                      # tables and figure -> sonuc/
```

## Photographs

The photographs are not redistributed. Each one can be downloaded from its Commons page; it remains under the licence given in the list (CC BY, CC BY-SA, CC0 or public domain) and must be attributed to its author.

## Licence

Source code: MIT (see `LICENSE`).
