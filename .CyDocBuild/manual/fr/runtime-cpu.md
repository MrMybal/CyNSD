---
id: runtime-cpu
title: Runtime CPU
description: Charger un asset et évaluer les corrections dans les sorties fournies.
section: Manuel CyNSD
order: 30
parent: overview
sourceRevision: 3
---


## Création et évaluation {#evaluate}

Inclure `cynsd/core/cpu_session.hpp` et lier `cynsd::core`. Charger un asset et créer une session par thread. La création copie l’asset et prépare un espace de travail d’inférence ; les sessions sont déplaçables et non copiables.

Ce corps de fonction suppose que `mesh` est un `RestMesh` et que `localRotations`/`skinningPalette` contiennent une rotation/matrice par os du squelette :

~~~cpp
auto asset = cynsd::loadAsset(assetPath);
if (!asset.ok()) return asset.status();
auto session = cynsd::CpuNsdSession::create(asset.value());
if (!session.ok()) return session.status();
std::vector<cynsd::Vec3> positions(mesh.vertexCount());
std::vector<cynsd::Vec3> normals(mesh.vertexCount());
return session.value().evaluate(mesh.view(), localRotations, skinningPalette,
                                cynsd::DeformOutput{positions, normals, {}});
~~~

`DeformOutput` contient des vues de sortie non propriétaires. Les attributs vides sont ignorés ; les autres flux doivent contenir le nombre de sommets attendu. Fournir les tangentes au repos et un flux de tangentes de sortie si elles sont nécessaires. Réutiliser les allocations entre trames.

## Contrat de pose et de géométrie {#contract}

- Utiliser des quaternions unitaires `(x, y, z, w)` relatifs au parent de chaque os, dans l’ordre du squelette.
- Les matrices de skinning sont `global(bone) * inverse(bind(bone))`, affines 3×4 en ordre ligne.
- `MeshView` expose les positions/normales au repos, les tangentes optionnelles et 4 ou 8 indices/poids d’os par sommet : la taille des tableaux indique le nombre. Donner les mêmes poids pour le bake et à l’exécution. Les poids sont finis et leur somme vaut un à 0,001 près ; les influences inutilisées ont un poids nul. D’autres poids sont refusés avec `InvalidArgument` et le numéro du sommet. `normalizeSkinWeights`, dans `cynsd/core/skinning.hpp`, prépare des poids sur 8 bits ou réduits à moins d’influences.
- Conserver le maillage au repos, l’ordre des sommets, le squelette et le skinning du bake. Le chemin CPU utilise les données du demandeur ; les valider avant l’évaluation.
- Les positions restent dans l’unité du maillage. `metersPerUnit` concerne les métriques et ne convertit pas la géométrie.

## Opérations publiques {#api}

| Méthode | Rôle |
| --- | --- |
| `poseFeatures(rotations, features)` | Écrire six valeurs par os actif |
| `inferNetwork(features, characters, outputs)` | Inférence PCA en lot ; sortie `characters × K` |
| `correctiveDeltas(outputs, dp, dn)` | Reconstruire les deltas au repos du mode 1 |
| `residualDeltas(mesh, features, dp, dn)` | Évaluer les deltas du mode 2 |
| `deform(mesh, features, skin, out)` | Exécuter l’inférence et la déformation |
| `deformFromOutputs(mesh, outputs, skin, out)` | Déformation du mode 1 depuis des coefficients fournis |
| `evaluate(mesh, rotations, skin, out)` | Construire les caractéristiques puis déformer un personnage |
| `decodedBasis()` | Lire la base FP16 décodée, facteurs appliqués |

`CpuSessionOptions` utilise par défaut les poids EMA, l’inférence FP32 et un lot maximal de 16 personnages pour `inferNetwork`. L’inférence émulant FP16 se sélectionne avec `precision`. Vérifier chaque `Status` ou `Result<T>` ; lire `status().message` en cas d’échec. Aucune exception ne traverse l’API publique : manquer de mémoire pendant un chargement, une sauvegarde, un bake ou la création d’une session donne le statut `OutOfRange`.

## Choisir CPU ou GPU {#choice}

Le chemin CPU convient aux outils et serveurs sans affichage et sert de référence pour l’[intégration GPU](doc:runtime-vulkan). Une session CPU décode la base en flottants ; sa consommation mémoire diffère donc de celle de la base FP16 compacte du GPU. Utiliser des sessions distinctes pour les threads concurrents ; une session réutilise un espace d’inférence mutable.
