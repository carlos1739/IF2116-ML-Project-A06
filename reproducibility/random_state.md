# Random State dan Split

- M6 inner/outer CV: seed 42; outer repeated stratified 5-fold dengan 2 pengulangan, inner stratified 3-fold.
- M7 diagnostik: train/test stratified 75/25, seed 42; threshold 0,5 hanya deskriptif.
- M7 permutation importance: 10 pengulangan, seed 42.
- M7 perturbasi numerik: seed 42.
- M7 sensitivitas split: seed 42, 17, 29, 53, dan 71; split saling tumpang tindih dan simpangan bakunya deskriptif.

M7 bukan holdout independen karena dataset, fitur, dan hasil telah ditinjau selama milestone. Jangan gunakan variasi split sebagai interval kepercayaan independen.
