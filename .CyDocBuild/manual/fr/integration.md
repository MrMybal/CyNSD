---
id: integration
title: CMake et distribution
description: Embarquer CyNSD ou utiliser un paquet CMake installé.
section: Manuel CyNSD
order: 50
parent: overview
sourceRevision: 2
---


## Embarquer les sources {#source}

CyNSD fournit des bibliothèques statiques avec les alias publics `cynsd::core`, `cynsd::bake` et, en option, `cynsd::vk`. Le cœur lie `cynnl::core` ; le runtime GPU lie aussi `cynnl::vk`.

~~~cmake
set(CYNSD_ENABLE_VULKAN OFF CACHE BOOL "" FORCE)
set(CYNNL_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/CyNNL" CACHE PATH "" FORCE)
add_subdirectory(third_party/CyNSD)
target_link_libraries(my_tool PRIVATE cynsd::core)
~~~

Placer les deux checkouts à ces emplacements du projet. Activer Vulkan et lier `cynsd::vk` pour une intégration moteur GPU, ou lier `cynsd::bake` pour l’apprentissage hors ligne. Les options de CLI/tests/benchmarks valent OFF par défaut quand CyNSD est un sous-répertoire. Coordonner la création des dépendances avec le build hôte pour éviter d’ajouter deux fois les mêmes cibles CyNNL.

## Paquet installé {#installed}

Utiliser un paquet CyNNL installé, 0.4.2 ou plus récent, et activer `CYNSD_USE_INSTALLED_CYNNL` ainsi que `CYNSD_INSTALL` :

~~~sh
cmake -S . -B build/install -G Ninja -DCMAKE_BUILD_TYPE=Release -DCYNSD_ENABLE_VULKAN=OFF -DCYNSD_USE_INSTALLED_CYNNL=ON -DCYNSD_INSTALL=ON -DCYNSD_BUILD_TESTS=OFF -DCMAKE_INSTALL_PREFIX=out/cynsd
cmake --build build/install
cmake --install build/install
~~~

Définir `CMAKE_PREFIX_PATH` au besoin pour que CMake trouve CyNNL et CyNSD installés. Le projet consommateur utilise :

~~~cmake
find_package(CyNSD 0.1 CONFIG REQUIRED)
target_link_libraries(my_tool PRIVATE cynsd::core)
~~~

Les règles d’installation exportent les bibliothèques, les en-têtes C++ publics, l’en-tête de version généré et le module Slang public sous `share/cynsd/slang`. Elles n’installent actuellement ni la CLI de bake ni le manuel. Les empaqueter séparément pour distribuer les outils et inclure tout le dossier `Documentation/` pour fournir ce manuel.

## Assets du runtime {#assets}

Distribuer chaque asset `.cynsd` avec le maillage au repos correspondant et les conventions de squelette attendues. L’asset contient les poids du réseau et les corrections, sans buffers de sommets du moteur ni objets Vulkan. Si le SPIR-V embarqué est désactivé, distribuer les programmes compilés correspondants et fournir leur source binaire. Conserver les notices CyNSD et tierces requises lors de la redistribution des bibliothèques ou de la documentation.
