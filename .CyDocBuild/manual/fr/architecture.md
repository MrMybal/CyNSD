---
id: architecture
title: Architecture et conventions
description: Comprendre les cibles, la reconstruction des corrections et le personnage de référence.
section: Manuel CyNSD
order: 60
parent: overview
sourceRevision: 3
---


## Bibliothèques {#targets}

| Cible | Alias public | Contenu |
| --- | --- | --- |
| `cynsd_core` | `cynsd::core` | Maths, squelette, LBS/DQS, PCA, lecture/écriture d’assets, session CPU, rig de référence |
| `cynsd_bake` | `cynsd::bake` | Données → PCA → apprentissage CPU/GPU → validation |
| `cynsd_vk` | `cynsd::vk` | Runtime Vulkan, apprentissage GPU et binaires shaders |
| `cynsd-bake` | — | CLI de bake du personnage intégré |
| `cynsd-bench` | — | Latence GPU, mémoire, précision et export OBJ |

Le cœur dépend uniquement de `cynnl::core`. Les cibles Vulkan optionnelles ajoutent `cynnl::vk` ; l’hôte des tests/benchmarks GPU utilise `cynnl::vk_headless`. Les tests emploient doctest. Voir l’[intégration CMake](doc:integration).

## Pourquoi l’espace de repos {#rest-space}

Le baker applique le skinning inverse aux positions/normales posées de référence pour obtenir les corrections au repos. Le réseau utilise uniquement les rotations locales des os actifs ; une transformation rigide globale ne modifie donc ni les caractéristiques ni la correction. Le runtime reconstruit les corrections avant le skinning. Un asset peut servir plusieurs instances partageant le rig et le maillage au repos.

## NeuralPca {#pca}

1. La SVD randomisée avec itérations de puissance compresse les deltas de position en K modes et une moyenne.
2. Une base de normales est ajustée par moindres carrés sur les scores de position.
3. Un MLP apprend `6 × activeBones` caractéristiques de pose → K coefficients (16/32/64/128).
4. Les modes de position/normale quantifiés utilisent FP16 et des facteurs par ligne.
5. La passe compute reconstruit les deltas, applique LBS/DQS et actualise le repère normale/tangente.

La base occupe `(K + 1) × 12` octets par sommet actif, plus les facteurs. Pour 50000 sommets et K=64, cela représente environ 37 Mio. `cynsd_deform.slang` traite un sommet par thread et jusqu’à quatre instances par thread : chaque entrée de base est réutilisée pour quatre personnages ; les coefficients du groupe résident en mémoire partagée. Le lot MLP comporte un échantillon par personnage.

## PerVertexResidual {#residual}

Le réseau par sommet reçoit la position au repos normalisée dans la boîte englobante du maillage et les caractéristiques de pose, puis produit les deltas de position/normale. `cynnlEvalInline` évalue son chemin FP16 dans `cynsd_residual.slang`. Aucune base PCA n’est stockée, mais les calculs du réseau sont répétés par sommet. Le compromis mémoire/précision doit être mesuré sur le personnage réel.

## Skinning et repère tangent {#skinning}

Un maillage a 4 ou 8 influences par sommet. LBS mélange les matrices 3×4 en ordre ligne de ses os. DQS mélange des quaternions duaux unitaires, avec alignement des signes sur l’hémisphère de l’influence de plus fort poids. Le CPU et le module Slang public emploient les mêmes opérations. Les normales sont corrigées au repos puis transformées par le 3×3 mélangé. Les tangentes sont réorthogonalisées face au résultat, avec un repli pour les tangentes au repos dégénérées ; leur orientation est conservée.

~~~text
p' = M (p_rest + dp)
n' = normalize(M_3x3 (n_rest + dn))
t' = Gram-Schmidt(normalize(M_3x3 t_rest), n')
~~~

## Apprentissage GPU {#training}

`cynsd::vk::trainNetworkGpu` téléverse une fois le jeu d’échantillons. Chaque étape enregistre `GatherKernel` de CyNNL et `VkNetwork::recordTrainStepIndirect`, à raison de 250 étapes par soumission. L’échantillonnage suit `CpuNetwork::trainStepGather` avec les mêmes graines. Les poids reviennent dans le `CpuNetwork` sérialisé dans l’asset. La PCA et la validation restent exécutées sur CPU.

## Référence intégrée {#reference}

`buildArmRig` génère un tube fermé torse/bras et une manche séparée, avec quatre influences osseuses par sommet. `referenceDeform` utilise une ligne centrale de Bézier lisse aux articulations ; le facteur radial `1/sqrt(lambda)` conserve le volume des sections. Le solveur répartit la torsion de l’avant-bras, ajoute le gonflement du biceps selon le coude et trois familles de plis : pliure du coude, rides hélicoïdales de torsion et plis d’aisselle. Il restitue le maillage au repos dans la pose de repos et reste invariant sous mouvement rigide global.

## Conventions de l’hôte {#conventions}

CyNSD ne définit ni l’unité ni le repère du moteur. `metersPerUnit` convertit uniquement les erreurs. Les quaternions utilisent le produit de Hamilton et l’ordre `(x,y,z,w)`. Les matrices sont 3×4 en ordre ligne ; celles du skinning sont globales multipliées par l’inverse du bind. Les erreurs utilisent `Status`/`Result<T>` de CyNNL. L’intégration conserve ses conventions `ExternalVkContext`, `IParallelExecutor`, allocateur hôte, plages de staging et `SpirvLibrary`. Le Slang public utilise `spirv_1_6`, l’organisation scalaire et les noms de points d’entrée conservés.
