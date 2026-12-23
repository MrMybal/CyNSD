---
id: format
title: Le format d’asset .cynsd
description: Référence de l’organisation, des CRC et de la sémantique du format 1.
section: Manuel CyNSD
order: 70
parent: architecture
sourceRevision: 3
---


Un fichier `.cynsd` contient un déformeur préparé : squelette, os actifs pilotant le réseau, table optionnelle des sommets creux, base corrective PCA FP16 (mode 1) et réseau CyNNL (image `.cynnl`). Il ne contient aucun objet Vulkan ni donnée du moteur ; `cynsd::core` le lit et l’écrit avec `serializeAsset`, `deserializeAsset`, `saveAsset` et `loadAsset`, déclarés dans `cynsd/core/asset.hpp`.

## Organisation {#layout}

Tous les entiers et flottants sont en petit-boutiste. Le fichier est organisé ainsi :

~~~text
FileHeader (64 octets)
SectionEntry[sectionCount] (32 octets chacun)
complément jusqu’à 64 octets
contenus des sections, chacun aligné sur 64 octets (zéros entre les sections)
~~~

La taille totale est un multiple de 64 octets, au maximum 4 Gio.

### FileHeader (64 octets) {#header}

| Offset | Type | Champ | Signification |
| ---: | --- | --- | --- |
| 0 | char[8] | magic | `C Y N S D \0 \r \n` |
| 8 | u32 | formatVersion | 1 (égalité stricte) |
| 12 | u32 | flags | bit 0 : base de normales présente ; bit 1 : stockage creux (VMAP présent) |
| 16 | u32 | sectionCount | nombre d’enregistrements SectionEntry |
| 20 | u32 | headerSize | 64 (taille de cet en-tête) |
| 24 | u64 | totalFileSize | taille du fichier en octets |
| 32 | u32 | payloadCrc32 | CRC32 des octets [headerSize, totalFileSize) : table, complément et contenus |
| 36 | u32 | headerCrc32 | CRC32 des octets [0, 36) |
| 40 | u8[24] | reserved | zéro |

Le CRC32 est IEEE 802.3 (`cynnl::crc32`, polynôme 0xEDB88320, valeur initiale et xor final 0xFFFFFFFF).

### SectionEntry (32 octets) {#section-entry}

| Offset | Type | Champ |
| ---: | --- | --- |
| 0 | char[4] | tag |
| 4 | u32 | flags (0) |
| 8 | u64 | offset (depuis le début du fichier, multiple de 64) |
| 16 | u64 | byteSize |
| 24 | u32 | crc32 du contenu |
| 28 | u32 | reserved (0) |

Le lecteur refuse les tags inconnus ou dupliqués, les sections qui se chevauchent ou sortent du fichier et tout CRC différent (`StatusCode::ChecksumMismatch`). Les erreurs structurelles renvoient `StatusCode::InvalidFormat`. Les translations et rotations d’os (unitaires), les valeurs MSCL et BASE doivent être finies.

### Sections {#sections}

| Tag | Obligatoire | Contenu |
| --- | --- | --- |
| `META` | toujours | MetaBlock, 256 octets (ci-dessous) |
| `BONE` | toujours | `boneCount` × BoneRecord (64 octets) |
| `ACTB` | toujours | `activeBoneCount` × u32, indices des os dont les rotations locales alimentent le réseau |
| `VMAP` | stockage creux | `vertexCount` × u32, slot de chaque sommet ou 0xFFFFFFFF (aucune correction) |
| `BASE` | mode 1 | `(K + 1) × activeVertexCount × 3` u32 (base FP16 empaquetée) |
| `MSCL` | mode 1 | `2 × (K + 1)` f32 (facteurs de position/normale par ligne de base) |
| `NNET` | toujours | réseau, image `.cynnl` (`cynnl::serializeNetwork`) |

#### MetaBlock (256 octets) {#metadata}

| Offset | Type | Champ |
|---:|---|---|
| 0 | u32 | deformerMode (0 = NeuralPca, 1 = PerVertexResidual) |
| 4 | u32 | skinningMethod (0 = linéaire, 1 = quaternion dual) |
| 8 | u32 | vertexCount (1 à 16 777 216) |
| 12 | u32 | activeVertexCount (slots ; au plus vertexCount, égal en stockage dense) |
| 16 | u32 | modeCount K (mode 1), sinon 0 |
| 20 | u32 | boneCount |
| 24 | u32 | activeBoneCount (≤ 10) |
| 28 | u32 | inputDim of the network (6 × activeBoneCount, + 3 en mode 2) |
| 32 | u32 | outputDim of the network (K en mode 1, 6 en mode 2) |
| 36 | u32 | flags (mêmes bits que l’en-tête) |
| 40 | u32 | restMeshCrc: CRC32 des positions au repos en octets FP32 (0 = non vérifié) |
| 44 | u32 | reserved |
| 48 | f32 | metersPerUnit (unité du maillage → mètres ; métriques uniquement) |
| 52 | f32 | residualPosScale (mode 2) |
| 56 | f32 | residualNrmScale (mode 2) |
| 60 | f32 | reserved |
| 64 | f32[3] | residualBoxMin (mode 2) |
| 76 | f32[3] | residualBoxInvExtent (mode 2) |
| 88 | f32 | lbsMeanErrorMm: skinning simple face à la référence sur les poses de validation |
| 92 | f32 | lbsMaxErrorMm |
| 96 | f32 | nsdMeanErrorMm: CyNSD vs ground truth on the validation poses |
| 100 | f32 | nsdMaxErrorMm |
| 104 | f32 | explainedVariance des K modes PCA sur les deltas d’apprentissage |
| 108 | f32 | bakeSeconds |
| 112 | u32 | trainPoses |
| 116 | u32 | validationPoses |
| 120 | u8[136] | reserved (zéro) |

Les champs `reserved` sont réservés et doivent valoir zéro.

#### BoneRecord (64 octets) {#bone-record}

| Offset | Type | Champ |
|---:|---|---|
| 0 | char[32] | name (UTF-8, complété par des zéros) |
| 32 | i32 | indice du parent (-1 = racine ; les parents précèdent les enfants) |
| 36 | f32[3] | translation au repos relative au parent |
| 48 | f32[4] | rotation au repos relative au parent (x, y, z, w) |

## Sémantique {#semantics}

### Caractéristiques de pose {#pose-features}

Pour chaque os actif `b` (ordre ACTB), le réseau reçoit les deux premières colonnes de sa matrice de rotation locale moins celles de l’identité (représentation 6D de Zhou et al., nulle au repos) :

~~~text
c0 = R e_x, c1 = R e_y
features[6 i .. 6 i + 5] = (c0.x - 1, c0.y, c0.z, c1.x, c1.y - 1, c1.z)
~~~

Les rotations locales étant relatives au parent, les caractéristiques et corrections restent inchangées sous un mouvement rigide global.

### Mode 1 (NeuralPca) {#pca}

Le réseau transforme les caractéristiques en K coefficients `c_1..c_K` ; `c_0 = 1`. Chaque ligne BASE `r` contient trois mots par slot `s` :

~~~text
word0 = half(dp.x) | half(dp.y) << 16
word1 = half(dp.z) | half(dn.x) << 16
word2 = half(dn.y) | half(dn.z) << 16
~~~

La ligne 0 est la correction moyenne ; la ligne k ≥ 1 correspond au mode PCA k − 1. Les corrections au repos du slot `s` sont :

~~~text
dp = sum_{r=0..K} c_r * MSCL[2 r]     * BASE[r][s].dp
dn = sum_{r=0..K} c_r * MSCL[2 r + 1] * BASE[r][s].dn
~~~

Les facteurs par ligne maintiennent les valeurs FP16 dans [-1, 1]. Un sommet dont le slot vaut 0xFFFFFFFF ne reçoit aucune correction.

### Mode 2 (PerVertexResidual) {#residual}

Le réseau est évalué une fois par sommet dont le slot diffère de 0xFFFFFFFF :

~~~text
input  = ((p_rest - residualBoxMin) * residualBoxInvExtent, pose features)
output = (dp / residualPosScale, dn / residualNrmScale)
~~~

Ici, `pose features` désigne les caractéristiques de pose.

### Skinning {#skinning}

`M` est le mélange des influences du sommet, 4 ou 8 : somme pondérée des matrices 3×4 en LBS ; somme pondérée et normalisée des quaternions duaux unitaires alignés sur le même hémisphère en DQS, avec l’influence de plus fort poids comme pivot (la première en cas d’égalité).

~~~text
p' = M (p_rest + dp)
n' = normalize(M_3x3 (n_rest + dn))
t' = Gram-Schmidt(normalize(M_3x3 t_rest), n')
~~~

L’orientation `t_rest.w` est conservée. Les matrices de skinning sont `global(bone) * inverse(bind(bone))` en ordre ligne 3×4.

## Gestion des versions {#versioning}

`formatVersion` change à chaque modification incompatible de l’organisation ; les lecteurs refusent les autres versions. De nouvelles sections optionnelles auraient de nouveaux tags dans une nouvelle version, car les tags inconnus sont des erreurs en version 1.
