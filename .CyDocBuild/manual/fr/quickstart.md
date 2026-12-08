---
id: quickstart
title: Compilation et premier bake
description: Compiler les cibles CPU ou Vulkan et générer un premier asset.
section: Manuel CyNSD
order: 10
parent: overview
sourceRevision: 1
---


## Prérequis {#requirements}

Utiliser un compilateur C++20, Ninja et **CMake 3.25 ou ultérieur pour les presets fournis** (schéma 6). La configuration CMake directe demande au minimum la version 3.23. MSVC 2022, Clang 17+ ou GCC 13+ conviennent. Sous Windows, compiler depuis un environnement développeur MSVC x64.

Placer CyNNL 0.4.0 à côté de CyNSD ou indiquer son checkout avec `-DCYNNL_DIR=...`. Un paquet CyNNL installé peut être sélectionné avec `-DCYNSD_USE_INSTALLED_CYNNL=ON`. Les tests utilisent doctest, normalement pris dans `third_party/doctest` de CyNNL ; un paquet installé ou `CYNSD_DOCTEST_DIR` convient également.

~~~sh
git clone https://github.com/MrMybal/CyNNL.git
git clone https://github.com/MrMybal/CyNSD.git
cd CyNSD
~~~

Utiliser un checkout CyNNL dont le projet est en version 0.4.0 ou ultérieure. La configuration CMake de CyNSD ne télécharge pas cette dépendance.

## Compilation CPU {#cpu}

~~~sh
cmake --preset cpu-release
cmake --build --preset cpu-release
ctest --preset cpu-release
~~~

Ce build produit `cynsd::core`, `cynsd::bake`, `cynsd-bake` et les tests CPU sans en-têtes Vulkan, loader ni Slang. Utiliser `cpu-debug` pour Debug.

Sans presets :

~~~sh
cmake -S . -B build/cpu -G Ninja -DCMAKE_BUILD_TYPE=Release -DCYNSD_ENABLE_VULKAN=OFF
cmake --build build/cpu
ctest --test-dir build/cpu --output-on-failure
~~~

## Préparer un premier asset {#first-bake}

Sous Windows :

~~~powershell
.\build\cpu-release\cynsd-bake.exe --out build/arm.cynsd --backend cpu --vertices 3000 --poses 120 --validation-poses 16 --steps 800
~~~

Sous Linux, employer `./build/cpu-release/cynsd-bake` avec les mêmes arguments. Cet exemple rapide réduit le jeu de données et la durée d’apprentissage. La commande affiche la taille de l’asset, le backend et les erreurs moyennes/maximales sur des poses de référence inédites. Elle écrit `build/arm.cynsd` ; la précision dépend des données et réglages choisis.

## Compilation Vulkan {#vulkan}

Installer un loader/pilote compatible Vulkan 1.3 et les en-têtes de développement. CyNNL fournit l’intégration Slang et recherche ou télécharge `slangc`. Le chemin GPU est optionnel.

~~~sh
cmake --preset vk-release
cmake --build --preset vk-release
ctest --preset vk-release
~~~

Le build ajoute `cynsd::vk`, les tests Vulkan et `bench/cynsd-bench`. Utiliser `vk-debug` pour Debug. Définir `CYNNL_VK_VALIDATION=1` pour activer les couches de validation lorsqu’elles sont disponibles. Voir l’[intégration Vulkan](doc:runtime-vulkan) pour les contrats de trames et de buffers.

## Options CMake {#options}

| Option | Valeur par défaut / rôle |
| --- | --- |
| `CYNSD_ENABLE_VULKAN` | ON ; runtime GPU optionnel |
| `CYNSD_EMBED_SPIRV` | ON ; intégration des programmes compilés |
| `CYNSD_BUILD_BAKE_CLI` | ON dans un build principal |
| `CYNSD_BUILD_TESTS` | ON dans un build principal |
| `CYNSD_BUILD_BENCHMARKS` | ON dans un build principal ; nécessite Vulkan |
| `CYNSD_WARNINGS_AS_ERRORS` | OFF ; avertissements stricts du compilateur |
| `CYNSD_INSTALL` | OFF ; export du paquet CMake ; nécessite CyNNL installé |

Consulter le [dépannage](doc:troubleshooting) si la configuration ou la création du périphérique échoue.
