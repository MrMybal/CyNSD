<table width="100%">
  <tr>
    <td width="300" align="left" valign="top">
      <a href="Documentation/Documentation.html#/fr/overview">Manuel</a><br>
      <a href="https://github.com/MrMybal/CyNSD">Dépôt</a><br><br>
      <sub>README</sub><br>
      <a href="README.md">English</a> · <a href="README.fr.md">Français</a>
    </td>
    <td width="400" align="center" valign="middle">
      <strong>CyNSD</strong><br>
      <sub>Cy Neural Skinning Deformer</sub>
    </td>
    <td width="300" align="right" valign="top">
      <p><sub>Licence de la bibliothèque</sub><br><a href="LICENSE"><strong>MIT</strong></a></p>
      <p><sub>Version</sub><br><a href="VERSION.fr.md"><strong>0.1.0</strong></a><br><strong>SOURCES</strong></p>
      <p><sub>C++20 · CPU / Vulkan</sub></p>
    </td>
  </tr>
</table>

<h1 align="center">CyNSD — Cy Neural Skinning Deformer</h1>

Corrections temps réel des muscles, du volume et des plis pour les développeurs de moteurs et d’outils d’animation. Apprendre hors ligne depuis des maillages de référence non linéaires, puis évaluer sur CPU ou avec C++20, Slang et Vulkan 1.3/1.4 à travers CyNNL 0.4.0.

> **Distribution des sources · 0.1.0**
>
> Compiler la bibliothèque et les outils en ligne de commande depuis les sources. Lire les [notes de version et limites](VERSION.fr.md) et le [suivi des problèmes](https://github.com/MrMybal/CyNSD/issues) avant d’intégrer un personnage.

## Ce que fournit CyNSD

Un petit réseau prédit les corrections à partir des rotations articulaires locales. CyNSD les applique au repos avant LBS ou DQS, puis actualise positions, normales et tangentes. Préparer un asset par type de personnage et le partager entre instances du même rig. Le moteur conserve la propriété du périphérique, des command buffers et des buffers de sommets.

- **NeuralPca :** un MLP par personnage prédit 16/32/64/128 poids PCA ; une passe compute reconstruit la base corrective FP16 et applique le skinning. Un lot de 16 personnages partage l’inférence et les lectures de la base.
- **PerVertexResidual :** un réseau est évalué par sommet dans le shader avec `cynnlEvalInline` ; aucune base PCA n’est stockée.
- **Assets portables :** les fichiers `.cynsd` versionnés et protégés par CRC32 contiennent le squelette, les os actifs, la table creuse optionnelle, la base, le réseau et les métriques. Le cœur ne nécessite pas Vulkan.
- **Baker hors ligne :** SVD randomisée en C++20, apprentissage CPU/GPU et validation sur poses inédites. La CLI comprend un torse + bras + manche avec gonflement musculaire, conservation du volume et plis directionnels. Les personnages personnalisés utilisent `bakeDeformer`.

### Performances de référence

Mesures existantes de `cynsd-bench` sur RTX 3090, personnage intégré, bake GPU tiny et 32 poses de validation inédites :

| Sommets | K | Personnages | Total GPU (ms) | Par personnage (ms) | Erreur moy. / max. (mm) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 50k | 64 | 1 | 0.103 | 0.103 | 0.24 / 4.0 |
| 50k | 64 | 16 | 0.296 | 0.019 | 0.24 / 4.0 |
| 100k | 64 | 16 | 0.550 | 0.034 | 0.36 / 6.3 |

L’erreur moyenne du LBS simple était d’environ 7.8 mm. Ces valeurs décrivent le rig et le matériel de démonstration. Voir les [mesures complètes et leur méthode](Documentation/Documentation.html#/fr/benchmarks).

---

## Installation

CyNSD est une bibliothèque fournie en sources avec une CLI de bake et de benchmark. Le cœur fonctionne sans Vulkan ; le runtime GPU nécessite un loader/pilote compatible. Aucune application graphique autonome n’est fournie.

Cloner les sources, compiler un preset ci-dessous, puis ouvrir `Documentation/Documentation.html` directement dans un navigateur. Conserver le dossier `Documentation/` entier. Le lecteur anglais/français utilise **CyDoc 0.2.0** et ne demande ni serveur, ni Node.js, ni réseau pour lire. GitHub affiche les fichiers HTML comme des sources ; ouvrir le fichier cloné localement pour utiliser le lecteur.

## Sources, compilation et bibliothèques nécessaires

### Prérequis

- Compilateur C++20 : MSVC 2022, Clang 17+ ou GCC 13+ ; Ninja.
- **CMake 3.25+ pour les presets fournis** (schéma 6) ; 3.23+ pour une configuration directe.
- [CyNNL 0.4.0](https://github.com/MrMybal/CyNNL) dans `../CyNNL`, ailleurs avec `CYNNL_DIR`, ou installé avec `CYNSD_USE_INSTALLED_CYNNL=ON`.
- Pour Vulkan : en-têtes de développement et loader/pilote Vulkan 1.3 ; CyNNL trouve ou télécharge `slangc`.
- Pour les tests : doctest, repris de `third_party` dans CyNNL ou fourni par paquet/`CYNSD_DOCTEST_DIR`.

### Récupérer les sources

~~~sh
git clone https://github.com/MrMybal/CyNNL.git
git clone https://github.com/MrMybal/CyNSD.git
cd CyNSD
~~~

### Compiler et lancer

Utiliser un environnement développeur MSVC x64 sous Windows.

~~~sh
cmake --preset cpu-release
cmake --build --preset cpu-release
ctest --preset cpu-release
~~~

Pour Vulkan, employer `vk-release` dans les trois commandes. Les presets Debug sont `cpu-debug` et `vk-debug`. Les options comprennent `CYNSD_ENABLE_VULKAN`, `CYNSD_EMBED_SPIRV`, `CYNSD_BUILD_BAKE_CLI`, `CYNSD_BUILD_TESTS`, `CYNSD_BUILD_BENCHMARKS`, `CYNSD_WARNINGS_AS_ERRORS` et `CYNSD_INSTALL`. Voir le [guide de compilation](Documentation/Documentation.html#/fr/quickstart) et l’[intégration CMake](Documentation/Documentation.html#/fr/integration).

Préparer le personnage intégré sous Windows :

~~~powershell
.\build\vk-release\cynsd-bake.exe --out build/arm.cynsd --backend auto --pca-modes 64 --preset tiny --vertices 50000 --dump-obj build/meshes
~~~

Sous Linux, employer `./build/vk-release/cynsd-bake`. Pour un build CPU, sélectionner `cpu-release` et `--backend cpu`. Le [guide de bake](Documentation/Documentation.html#/fr/baking) décrit les réglages et jeux de références personnalisés. Lier `cynsd::core` pour l’évaluation CPU, `cynsd::bake` pour l’apprentissage ou `cynsd::vk` pour l’intégration moteur GPU.

<details>
<summary>Enregistrement d’une trame Vulkan</summary>

Inclure `cynsd/vk/vk_session.hpp`. Après création de la session et achèvement du travail précédent utilisant ce slot :

~~~cpp
session.beginFrame(slot);
for (uint32_t i = 0; i < characterCount; ++i) {
    auto st = session.setInstancePose(i, localRotations[i], skinningPalette[i]);
    if (!st.ok()) return st;
}
auto st = session.recordDeform(cmd, characterCount, instanceOutputs, layout);
if (!st.ok()) return st;
session.recordOutputBarrier(cmd, VK_PIPELINE_STAGE_2_VERTEX_ATTRIBUTE_INPUT_BIT,
                            VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT);
~~~

Le moteur fournit un `InstanceOutput` par personnage et conserve la responsabilité des soumissions, fences et durées de vie des buffers. Voir le [contrat complet de propriété et synchronisation](Documentation/Documentation.html#/fr/runtime-vulkan). Le module public `shaders/public/cynsd.slang` permet une intégration dans la propre passe shader du moteur.

</details>

---

## Licence

CyNSD utilise la [licence MIT](LICENSE). L’implémentation est indépendante ; aucun code, donnée ou shader d’un autre produit de déformation ML n’est inclus.

### Bibliothèques tierces


| Bibliothèque · sources | Licence · texte | Utilisation / périmètre |
| --- | --- | --- |
| [CyNNL 0.4.0](https://github.com/MrMybal/CyNNL) | [MIT](https://github.com/MrMybal/CyNNL/blob/main/LICENSE) | Cœur obligatoire ; inférence/apprentissage Vulkan optionnels |
| [volk](https://github.com/zeux/volk) | [MIT](https://github.com/zeux/volk/blob/master/LICENSE.md) | Chargement des fonctions Vulkan via CyNNL ; builds GPU |
| [Vulkan headers](https://github.com/KhronosGroup/Vulkan-Headers) | [Apache-2.0 OR MIT, conditions par fichier](https://github.com/KhronosGroup/Vulkan-Headers/blob/main/LICENSE.md) | Compilation GPU ; conserver les notices de chaque fichier |
| [Slang](https://github.com/shader-slang/slang) | [Apache-2.0 avec exception LLVM et notices des composants](https://github.com/shader-slang/slang/blob/master/LICENSE) | Compilateur shaders GPU optionnel, trouvé/téléchargé par CyNNL |
| [doctest 2.4.11](https://github.com/doctest/doctest) | [MIT](https://github.com/doctest/doctest/blob/v2.4.11/LICENSE.txt) | Tests uniquement |
| [CyDoc 0.2.0](https://github.com/MrMybal/CyDoc/tree/v0.2.0) | [MIT](Documentation/DocData/CyDoc.LICENSE.txt) | Lecteur de documentation hors ligne distribué |
| [marked](https://github.com/markedjs/marked) / [PrismJS](https://github.com/PrismJS/prism) / [esbuild](https://github.com/evanw/esbuild) | [MIT](https://github.com/markedjs/marked/blob/v17.0.1/LICENSE.md) / [MIT](https://github.com/PrismJS/prism/blob/v1.30.0/LICENSE) / [MIT](https://github.com/evanw/esbuild/blob/v0.25.12/LICENSE.md) | Outils de génération CyDoc ; lecture sans Node.js |
| [TypeScript](https://github.com/microsoft/TypeScript) | [Apache-2.0](https://github.com/microsoft/TypeScript/blob/v5.9.3/LICENSE.txt) | Compilation de CyDoc depuis les sources uniquement |


Conserver les notices tierces complètes lors de la redistribution de leurs composants. Le tableau indexe les composants et leur périmètre ; les distributions optionnelles de pilotes/SDK Vulkan conservent leurs conditions. Voir l’[index des notices](THIRD_PARTY_NOTICES.md).

## Références et liens

- [Manuel anglais](Documentation/Documentation.html#/en/overview) · [Manuel français](Documentation/Documentation.html#/fr/overview)
- [Architecture](docs/ARCHITECTURE.md) · [Format d’asset](docs/FORMAT.md)
- [Notes de version](VERSION.fr.md)
- [Dépôt des sources](https://github.com/MrMybal/CyNSD) · [Suivi des problèmes](https://github.com/MrMybal/CyNSD/issues)
