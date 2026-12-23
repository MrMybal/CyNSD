---
id: runtime-vulkan
title: Intégration moteur Vulkan
description: Enregistrer l’inférence en lot et la déformation dans le command buffer du moteur.
section: Manuel CyNSD
order: 40
parent: overview
sourceRevision: 3
---


## Propriété et création {#creation}

Inclure `cynsd/vk/vk_session.hpp` et lier `cynsd::vk`. Fournir le `cynnl::vk::VkContext`, la queue et le command pool du moteur, un asset préparé et le maillage original au repos. La création téléverse le maillage, la base et le réseau de façon synchrone avec une soumission de queue. Conserver le contexte/périphérique hôte pendant toute la durée de vie de la session.

~~~cpp
auto created = cynsd::vk::VkNsdSession::create(
    ctx, queue, commandPool, asset, restMesh.view(),
    {.maxInstances = 16, .maxFramesInFlight = 2});
if (!created.ok()) return created.status();
auto session = std::move(created.value());
~~~

Ce fragment suppose une fonction renvoyant `Status` et des entrées possédées par le moteur. Toutes les instances d’une session partagent l’asset du personnage. `checkRestMeshCrc` vaut true par défaut ; les poids EMA et la sélection automatique du backend d’inférence sont activés par défaut. Le maillage au repos a 4 ou 8 influences de skinning par sommet, d’après la taille de ses tableaux ; 8 prennent 32 octets de plus par sommet, et environ 0,02 ms de plus pour 16 personnages de 50 000 sommets (RTX 3090). Les poids de skinning doivent être finis et de somme un à 0,001 près, sinon la création renvoie `InvalidArgument` : appeler d’abord `cynsd::normalizeSkinWeights` s’ils sont sur 8 bits ou réduits à moins d’influences.

## Enregistrer une trame {#frame}

Attendre la fin du travail GPU précédent utilisant `slot`, puis mettre ce slot à jour. Enregistrer au maximum une passe de déformation par slot avant sa réutilisation. Le moteur gère le début/la fin des command buffers, les soumissions et les fences de trames.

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

`instanceOutputs` est une séquence de `cynsd::vk::InstanceOutput`, contenant chacun un `BufferSlice` CyNNL. CyNSD enregistre le lot MLP, sa barrière et la déformation ; il ne soumet pas le travail par trame. Le moteur doit aussi ordonner les écritures après les lectures antérieures du buffer de sortie. Pour un refit BLAS, utiliser le stage/access de construction des structures d’accélération du consommateur et conserver les usages de buffers et synchronisations nécessaires au moteur.

## Organisation des sommets {#layout}

Chaque buffer de sortie demande `VK_BUFFER_USAGE_STORAGE_BUFFER_BIT` et assez d’espace pour sa tranche. Le sommet `v` est écrit à `slice.offset + v * layout.stride`. Les offsets et le stride sont exprimés en octets et doivent satisfaire les contrôles d’alignement et d’organisation de l’API.

~~~cpp
cynsd::vk::VertexLayout layout;
layout.stride = 40;
layout.positionOffset = 0;
layout.normalOffset = 12;
layout.tangentOffset = 24;
~~~

Cette organisation entrelacée écrit les attributs FP32 position `float3`, normale `float3` et tangente `float4`. Les tangentes nécessitent celles du repos. Utiliser `kNoAttribute` pour ignorer un attribut. L’organisation par défaut écrit les positions avec un stride de 12 octets. Les instances partageant un `VkBuffer` sont regroupées dans un dispatch. `VertexLayout` possède un stride commun aux attributs sélectionnés ; employer une organisation compatible sans supposer de strides indépendants par plan.

## Positions précédentes pour les vecteurs de mouvement {#previous}

L’anti-crénelage temporel et le flou de mouvement ont besoin de la position de chaque sommet dans la trame précédente. Créer la session avec `previousPositions = true`, donner un `previousStride` au layout et une destination à chaque instance :

~~~cpp
layout.previousStride = 16; // buffer float4, w n’est pas écrit ; 12 = float3 compacts
instanceOutputs[i].previousPositions = previousSlices[i];
// à chaque trame, après beginFrame(slot), pour chaque instance qui a bougé :
auto st = session.setInstancePreviousPose(i, previousRotations[i], previousPalette[i]);
if (!st.ok()) return st;
~~~

Le moteur fournit la pose précédente, car lui seul sait quel personnage portait cet indice d’instance une trame plus tôt. La redonner à chaque trame ; sans elle, la position précédente est égale à la position courante, donc sans mouvement. Utiliser la palette de la trame précédente, avec son placement dans le monde si les palettes le contiennent. La destination peut être un buffer séparé ou une partie libre du même buffer de sommets, tant qu’aucun octet n’est écrit deux fois.

L’option double les données par instance et le lot MLP. Le mode PCA lit sa base une seule fois pour les deux poses ; le mode résiduel évalue son réseau deux fois par sommet. `cynsd-bench --previous` mesure la différence sur votre GPU. Sur CPU, évaluer la pose précédente avec un `DeformOutput` qui ne contient que les positions.

## Passes séparées et shaders {#advanced}

- `setInstanceFeatures` accepte les caractéristiques de pose précalculées au lieu des rotations.
- `recordInfer` écrit les coefficients du mode 1 et ne fait rien en mode résiduel.
- `recordDeformPass` consomme ces coefficients ou un buffer `coefficientsOverride` valide, organisé en `[instance][K]` FP32. Avec `previousPositions`, c’est `[instance][2][K]`, courant puis précédent, comme dans `coefficientBuffer()`.
- `coefficientBuffer()`, `inferBackend()` et `memoryStats()` exposent les coefficients, le backend sélectionné et les coûts en mémoire GPU.
- Avec `CYNSD_EMBED_SPIRV=OFF`, fournir un `IShaderBinarySource` dans `shaderSource` ; `SpirvLibrary` peut fournir les binaires externes. Les mettre à jour en même temps que la bibliothèque C++ : des programmes plus anciens que la prise en charge des 8 influences liraient mal un tel maillage ; `previousPositions` demande `cynsd_deform_previous` ou `cynsd_residual_previous`.
- Les moteurs appliquant les corrections dans leur propre passe peuvent écrire `import cynsd;` à partir de `shaders/public/cynsd.slang`. Le module fournit le décodage de base, LBS/DQS et la mise à jour du repère ; il ne remplace pas l’inférence et les buffers du moteur.

La session n’est pas thread-safe. Avec `maxFramesInFlight = 0`, elle possède un slot ; le moteur attend avant de le réutiliser. Voir le [dépannage du runtime](doc:troubleshooting#frames) en cas de scintillement ou d’erreurs de validation.
