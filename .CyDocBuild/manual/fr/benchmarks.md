---
id: benchmarks
title: Mesures de performances
description: Interpréter latence, précision, mémoire et commande de benchmark.
section: Manuel CyNSD
order: 80
parent: overview
sourceRevision: 2
---


## Référence RTX 3090 {#results}

Personnage intégré torse + bras + manche, bake GPU (preset `tiny`, 400 poses d’apprentissage, 200 à 100k sommets), erreurs sur 32 poses inédites face au solveur non linéaire. Timestamps GPU : médiane de 200 itérations, meilleur résultat de cinq séries. La sortie est un buffer entrelacé en mémoire GPU locale (position + normale + tangente). `MLP` désigne un lot CyNNL pour tous les personnages (CoopVec) et `déformation` désigne `cynsd_deform.slang`.

| sommets | K | personnages | MLP (ms) | déformation (ms) | total (ms) | par personnage (ms) | CPU 1 personnage (ms) | erreur moy. / max. mm (LBS) |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 10k | 32 | 1 | 0.025 | 0.012 | 0.037 | 0.037 | 0.34 | 0.21 / 4.6 (7.80 / 87.3) |
| 10k | 32 | 16 | 0.045 | 0.039 | 0.085 | 0.005 | - | 0.21 / 4.6 (7.80 / 87.3) |
| 10k | 64 | 1 | 0.048 | 0.030 | 0.078 | 0.078 | 0.30 | 0.21 / 3.6 (7.80 / 87.3) |
| 10k | 64 | 16 | 0.049 | 0.055 | 0.104 | 0.007 | - | 0.21 / 3.6 (7.80 / 87.3) |
| 50k | 32 | 1 | 0.044 | 0.037 | 0.081 | 0.081 | 0.96 | 0.23 / 5.1 (7.78 / 87.3) |
| 50k | 32 | 16 | 0.045 | 0.173 | 0.218 | 0.014 | - | 0.23 / 5.1 (7.78 / 87.3) |
| 50k | 64 | 1 | 0.046 | 0.057 | 0.103 | 0.103 | 1.79 | 0.24 / 4.0 (7.78 / 87.3) |
| 50k | 64 | 16 | 0.047 | 0.249 | 0.296 | 0.019 | - | 0.24 / 4.0 (7.78 / 87.3) |
| 100k | 32 | 1 | 0.045 | 0.066 | 0.111 | 0.111 | 2.17 | 0.35 / 6.5 (7.78 / 87.3) |
| 100k | 32 | 16 | 0.046 | 0.328 | 0.374 | 0.023 | - | 0.35 / 6.5 (7.78 / 87.3) |
| 100k | 64 | 1 | 0.046 | 0.107 | 0.154 | 0.154 | 3.94 | 0.36 / 6.3 (7.78 / 87.3) |
| 100k | 64 | 16 | 0.048 | 0.502 | 0.550 | 0.034 | - | 0.36 / 6.3 (7.78 / 87.3) |

- La déformation d’un personnage de 50k sommets avec K=64 prend 0.057 ms ; le coût MLP (~0.045 ms) dépend peu du nombre d’instances, soit environ 0.02 ms par personnage pour 16 instances.
- Précision : erreur moyenne de 21 à 38 fois inférieure à LBS (7.8 mm → 0.21–0.36 mm, maximum 87 mm → 4–6 mm).
- VRAM par type de personnage : base FP16 de 18.9 Mio (50k, K=32), 37.2 Mio (50k, K=64) ou 74.5 Mio (100k, K=64) ; réseau de 31–42 Kio. Cela représente 8–16 % des 400 poses FP32 brutes reproduites.
- Mode 2 (réseau par sommet sans base) : 0.32 ms à 10k ou 0.94 ms à 50k par personnage, erreur moyenne de 1.9 mm. Sur ce personnage, c’est un chemin de référence avec environ dix fois plus de calculs et quatre fois moins de précision.
- Bake GPU : environ une seconde d’apprentissage à 50k sommets, plus PCA et validation sur CPU.

L’option `cynsd-bench --dump-meshes DIR` exporte une pose marquée du personnage 50k (flexion du coude de 126°, torsion du poignet de 74°) : `lbs_only.obj` présente 12.4 mm d’erreur moyenne face à `gt_pose.obj`, contre 0.28 mm pour `cynsd_deformed.obj` relu depuis le GPU.

## Lancer le benchmark {#run}

~~~powershell
.\build\vk-release\bench\cynsd-bench.exe --report build/bench.md --dump-meshes build/meshes
~~~

Le benchmark prépare chaque configuration sur GPU puis mesure les timestamps pour 10k/50k/100k sommets × K=32/64 × 1/16 personnages, la mémoire et le mode résiduel. `--dump-meshes` exporte `rest.obj`, `gt_pose.obj`, `lbs_only.obj`, `cynsd_deformed.obj` et un README des erreurs. `--previous` et `--influences` mesurent aussi les positions de l’image précédente, et 8 influences de skinning par sommet contre 4. Les résultats dépendent du GPU, du pilote, du build et des données ; le tableau décrit ce rig synthétique et ne garantit pas la latence ou la précision d’autres personnages.
