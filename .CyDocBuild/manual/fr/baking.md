---
id: baking
title: Préparer un personnage
description: Choisir les réglages et fournir vos propres références posées.
section: Manuel CyNSD
order: 20
parent: overview
sourceRevision: 2
---


## Personnage intégré {#demo}

La CLI prépare un torse, un bras et une manche générés. Son solveur de référence non linéaire ajoute la conservation du volume articulaire, une torsion répartie, le gonflement du biceps et des plis directionnels. Aucun asset externe n’est nécessaire. La CLI utilise actuellement ce rig intégré ; les autres personnages passent par l’API C++.

~~~powershell
.\build\vk-release\cynsd-bake.exe --out build/arm.cynsd --backend auto --pca-modes 64 --preset tiny --vertices 50000 --dump-obj build/meshes
~~~

L’export OBJ contient `rest.obj`, `gt_pose.obj`, `lbs_only.obj` et `cynsd_deformed.obj` pour une pose de validation. Avec DQS, le fichier historiquement nommé `lbs_only.obj` contient le résultat du skinning simple sélectionné. Ouvrir ces fichiers dans votre outil 3D habituel pour les comparer.

## Réglages {#settings}

| Argument | Valeurs / défaut |
| --- | --- |
| `--out` | Chemin de l’asset ; `arm.cynsd` |
| `--backend` | `auto`, `gpu`, `cpu` ; auto utilise un périphérique Vulkan disponible ou le CPU |
| `--mode` | `pca` ou `residual` ; pca |
| `--pca-modes` | 16, 32, 64, 128 ; 32 |
| `--preset` | `tiny` (2 × 32 neurones cachés, 4000 étapes) ou `balanced` (3 × 64, 8000 étapes) |
| `--skinning` | `lbs` ou `dqs` ; lbs |
| `--vertices` | Nombre cible de sommets de démonstration ; 20000 |
| `--poses` / `--validation-poses` | Nombre de poses d’apprentissage / inédites ; 400 / 64 |
| `--steps`, `--batch`, `--lr` | Surcharge des paramètres d’apprentissage du preset |
| `--sparse` / `--sparse-threshold-mm` | Omettre les corrections sous le seuil sur toutes les poses d’apprentissage ; 0.05 mm |
| `--no-normals` | Désactiver la base des corrections de normales |
| `--no-sleeve` | Générer uniquement le corps |
| `--seed` | Graine aléatoire ; 7 |
| `--dump-obj` | Dossier d’export |
| `--quiet` | Désactiver l’affichage de progression |

Lancer `cynsd-bake --help` pour les options de l’exécutable installé. Le backend explicite `gpu` échoue sans chemin GPU disponible ; `auto` peut revenir au CPU.

## Vos propres données {#custom-data}

Inclure `cynsd/bake/baker.hpp` et lier `cynsd::bake`. Préparer un `RestMesh`, un `Skeleton` et des `GroundTruthSet` séparés pour l’apprentissage et la validation. Chaque ensemble contient les poses, puis les positions et normales posées dans l’ordre des poses (P × V). Conserver la même topologie, le même ordre de sommets et le même ordre des os dans chaque échantillon.

~~~cpp
cynsd::bake::BakeInput input;
input.mesh = &restMesh;
input.skeleton = &skeleton;
input.activeBones = activeBones;
input.metersPerUnit = 0.01f;
input.train = &trainingTruth;
input.validation = &validationTruth;

cynsd::bake::BakeSettings settings;
settings.backend = cynsd::bake::BakeBackend::Cpu;
settings.pcaModes = 64;
auto baked = cynsd::bake::bakeDeformer(input, settings);
if (!baked.ok()) return baked.status();
return cynsd::saveAsset(baked.value().asset, outputPath);
~~~

Cet exemple de corps de fonction suppose que le moteur possède déjà le maillage, le squelette, les indices d’os et les jeux de données nommés. Le bake CPU ne demande aucun contexte Vulkan. Le bake GPU fournit aussi un `GpuTrainerContext` à travers `BakeSettings::gpu` ; sa définition publique figure dans `cynsd/vk/vk_trainer.hpp`.

## Précision et stockage {#accuracy}

Le baker applique le skinning inverse aux références pour obtenir les deltas au repos. La PCA compresse les deltas de position et ajuste les modes de normales ; CyNNL apprend la correspondance entre caractéristiques de pose et coefficients. La base utilise FP16 avec des facteurs par ligne. Le mode résiduel apprend les deltas de position/normale par sommet sans PCA.

Utiliser des poses inédites couvrant l’enveloppe des mouvements. `validateAsset` renvoie les erreurs moyennes/maximales du skinning simple et de CyNSD en millimètres. Sans données de validation, les métriques stockées restent à zéro ; cela ne correspond pas à une erreur nulle mesurée. Augmenter la couverture des poses, les modes ou la durée d’apprentissage si le [résultat est insuffisant](doc:troubleshooting#accuracy). Refaire le bake après modification du maillage au repos, du squelette, des poids de skinning ou de la méthode de skinning.
