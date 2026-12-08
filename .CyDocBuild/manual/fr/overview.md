---
id: overview
title: CyNSD
description: Apprendre des corrections hors ligne et les évaluer dans un moteur.
section: Manuel CyNSD
order: 0

sourceRevision: 1
---


## Rôle de CyNSD {#purpose}

CyNSD (Cy Neural Skinning Deformer) est une bibliothèque C++20 destinée aux développeurs de moteurs et d’outils d’animation. Elle apprend des corrections de muscles, de volume et de plis à partir de maillages de référence posés, puis les applique avant le skinning linéaire (LBS) ou par quaternions duaux (DQS). Le cœur ne dépend pas de Vulkan ; le runtime GPU optionnel utilise Slang et Vulkan 1.3/1.4 à travers CyNNL 0.4.0.

CyNSD 0.1.0 est disponible sous forme de sources. Un asset `.cynsd` est préparé une fois par type de personnage, puis utilisé par plusieurs instances du même rig. CyNSD ne fournit pas de plug-in DCC ni d’éditeur de personnages autonome.

## Choisir un parcours {#start}

1. [Compiler la bibliothèque et préparer le personnage de démonstration](doc:quickstart).
2. [Préparer vos propres données d’apprentissage](doc:baking#custom-data).
3. Intégrer le [runtime CPU](doc:runtime-cpu) ou le [runtime Vulkan](doc:runtime-vulkan).
4. Consulter l’[architecture](doc:architecture), le [format d’asset](doc:format) et les [mesures de performances](doc:benchmarks).

## Deux modes de déformation {#modes}

| Mode | Évaluation du réseau | Données correctives par sommet |
| --- | --- | --- |
| `NeuralPca` | Un petit MLP par personnage ; les rotations articulaires produisent K poids PCA | Base FP16, K = 16, 32, 64 ou 128 |
| `PerVertexResidual` | Une évaluation du MLP par sommet, à partir de sa position au repos et de la pose | Aucune base PCA |

Le mode PCA partage le lot d’inférence et les lectures de la base entre instances. Le mode résiduel réduit la mémoire consacrée à la base au prix de calculs supplémentaires. Les deux acceptent quatre influences osseuses par sommet, un stockage creux optionnel des corrections et dix os actifs au maximum pour piloter le réseau.

## Parcours des données {#workflow}

~~~diagram
{"type":"flow","title":"Des poses de référence à la déformation temps réel","description":"L’apprentissage hors ligne produit un asset réutilisable. Le runtime l’applique à la pose courante.","nodes":[{"id":"truth","label":"Maillage au repos + références posées","x":0,"y":0},{"id":"bake","label":"PCA + apprentissage du réseau","x":240,"y":0},{"id":"asset","label":"Asset .cynsd","x":480,"y":0},{"id":"runtime","label":"Runtime CPU ou Vulkan","x":720,"y":0}],"edges":[{"from":"truth","to":"bake"},{"from":"bake","to":"asset"},{"from":"asset","to":"runtime"}]}
~~~

Les positions conservent l’unité et le repère du maillage au repos. `metersPerUnit` convertit les erreurs en millimètres. Les corrections dépendent des rotations articulaires locales et restent inchangées sous une transformation rigide globale.

## Licence et dépendances {#license}

CyNSD utilise la licence MIT. CyNNL 0.4.0 est sa bibliothèque obligatoire. Vulkan, volk, les en-têtes Vulkan et Slang concernent le build GPU optionnel ; doctest sert aux tests. Ce manuel utilise le lecteur CyDoc 0.2.0 sous sa propre licence MIT, conservée dans la documentation distribuée. Voir l’[index des licences et dépendances](https://github.com/MrMybal/CyNSD/blob/main/README.fr.md#licence).
