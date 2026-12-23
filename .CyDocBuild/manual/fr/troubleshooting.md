---
id: troubleshooting
title: Dépannage
description: Diagnostiquer les problèmes de compilation, périphérique, asset et déformation.
section: Manuel CyNSD
order: 90
parent: overview
sourceRevision: 3
---


## CyNNL ou doctest introuvable {#dependencies}

**Symptôme :** CMake signale l’absence des sources CyNNL ou de l’en-tête doctest.

Définir `CYNNL_DIR` vers un checkout en version 0.4.2 ou ultérieure, ou choisir `CYNSD_USE_INSTALLED_CYNNL=ON` pour un paquet installé. L’organisation par défaut comporte deux dossiers voisins, `CyNSD` et `CyNNL`. Pour les tests, fournir `CYNSD_DOCTEST_DIR` ou un paquet doctest installé si le checkout CyNNL ne contient pas l’en-tête embarqué. Reconfigurer et vérifier la dépendance indiquée par CMake.

## Échec de preset ou de compilateur {#build}

**Symptôme :** CMake refuse le schéma de preset 6 ou Ninja ne trouve aucun compilateur.

Employer CMake 3.25+ pour les presets fournis. CMake 3.23+ peut utiliser une configuration directe `-S`/`-B` sans ces presets. Sous Windows, utiliser un environnement développeur MSVC x64 et installer Ninja. Choisir un nouveau dossier de build après un changement de générateur ou de famille de compilateur.

## Périphérique Vulkan ou validation indisponible {#device}

**Symptôme :** La création du périphérique échoue ou la CLI CPU refuse `--backend gpu`.

Vérifier que la bibliothèque est compilée avec `CYNSD_ENABLE_VULKAN=ON` et que l’hôte fournit un loader/pilote Vulkan compatible. Le backend GPU explicite demande un périphérique utilisable ; employer `auto` ou `cpu` pour revenir au CPU. Si `CYNNL_VK_VALIDATION=1` est défini, installer `VK_LAYER_KHRONOS_validation`. Sans demande de validation, laisser la variable absente. La réussite du build CPU ne prouve pas la disponibilité du GPU.

## Asset rejeté {#asset}

**Symptôme :** Le chargement renvoie `InvalidFormat`/`ChecksumMismatch` ou la création de session refuse le maillage au repos.

Lire le message du statut retourné. Conserver le fichier `.cynsd` complet, ne pas modifier ses octets et refaire le bake s’il est tronqué ou incompatible. Les lecteurs du format 1 refusent les sections inconnues et les autres versions. Pour un CRC du maillage différent, utiliser exactement les positions et l’ordre des sommets du bake ou régénérer l’asset pour le maillage modifié. Désactiver un contrôle ne répare pas les données incompatibles. Un asset contient au plus 16 777 216 sommets, et les valeurs non finies sont refusées.

**Symptôme :** Le statut indique que la somme des poids de skinning d’un sommet n’est pas 1.

Les poids sont sur 8 bits, ont été réduits à moins d’influences ou sont endommagés. Appeler `cynsd::normalizeSkinWeights` sur la copie donnée à CyNSD, pour le bake et à l’exécution. Avant ce contrôle, une somme de 0,9 rapprochait le sommet de l’origine de 10 % sans message.

## Erreur de validation trop élevée {#accuracy}

**Symptôme :** CyNSD n’améliore pas suffisamment le skinning simple.

Comparer les références inédites avec les mêmes unités et conventions de skinning. Vérifier l’ordre des quaternions locaux, des parents et la palette. Ajouter des poses représentatives, augmenter les modes PCA ou utiliser le preset balanced/un apprentissage plus long. Examiner les erreurs moyenne et maximale ; une moyenne faible peut masquer des défauts localisés. Des métriques nulles sans jeu de validation signifient une absence de mesure. Le mode résiduel n’est pas automatiquement plus précis que la PCA.

## Scintillement, sommets corrompus ou synchronisation {#frames}

**Symptôme :** Le résultat varie entre trames ou la validation signale un conflit d’accès aux données.

Attendre la fin de l’utilisation précédente d’un slot avant `beginFrame(slot)` ; enregistrer au maximum une passe de déformation par slot. Vérifier les tailles des tranches, les offsets multiples de quatre, le stride, le nombre d’os, l’ordre des sommets et l’usage storage-buffer. Préserver l’ordre écriture-après-lecture du moteur et enregistrer une barrière vers le consommateur réel après les écritures compute. Comparer les sorties CPU/GPU avec le même asset et les mêmes coefficients avant d’examiner les écarts de précision du réseau.

## Signaler un problème {#issues}

Utiliser le [suivi des problèmes CyNSD](https://github.com/MrMybal/CyNSD/issues). Indiquer les versions CyNSD/CyNNL, le système, le compilateur, le GPU/pilote si pertinent, le statut retourné et un petit exemple reproductible avec des données de démonstration non privées.
