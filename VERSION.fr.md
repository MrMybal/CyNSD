# CyNSD 0.1.0

Distribution des sources du Cy Neural Skinning Deformer. La version de la bibliothèque est indépendante du lecteur CyDoc **0.2.0** utilisé pour le manuel.

## Contenu

- Cœur C++20 avec mathématiques de squelette, LBS/DQS, PCA randomisée, inférence CPU et format d’asset version 1 protégé par CRC32.
- Baker CPU/GPU hors ligne, erreurs sur poses inédites, corrections creuses et personnage de référence torse/bras/manche intégré.
- Runtime Vulkan 1.3/1.4 et module Slang optionnels, reconstruction de la base PCA FP16, mode résiduel par sommet et instances en lot.
- Outils de bake/benchmark en ligne de commande, tests CPU/Vulkan, intégration CMake et documentation hors ligne anglais/français.

## Disponibilité et limites

- Compilation depuis les sources ; ce dépôt ne fournit ni application graphique autonome ni plug-in DCC.
- La CLI prépare le personnage intégré. Fournir les jeux de données des personnages personnalisés à travers l’API C++ de bake.
- Le réseau accepte jusqu’à 10 os actifs et quatre influences de skinning par sommet. Les nombres de modes PCA sont 16, 32, 64 ou 128.
- Les assets doivent correspondre au maillage au repos, aux conventions du squelette et au skinning utilisés pour le bake. Le format 1 refuse les sections inconnues et les autres versions.
- Une session n’est pas thread-safe. Les slots de trames Vulkan et la synchronisation des buffers de sortie relèvent du moteur.
- Précision et vitesse dépendent du personnage, des données d’apprentissage, du backend et du matériel. Les mesures RTX 3090 publiées décrivent le rig synthétique de référence.
- Les builds GPU demandent un pilote/loader Vulkan compatible et la compilation Slang. La validation demande aussi les couches de validation.
- Les presets CMake nécessitent 3.25+ ; la configuration directe accepte 3.23+. L’installation du paquet demande CyNNL installé ; les règles actuelles couvrent bibliothèques, en-têtes et module Slang, sans CLI ni manuel.

## Non publié

Corrections de l’audit du 22 décembre 2026, pas encore publiées sous un nouveau numéro de version.

- **B1, un os sans poids ne retourne plus un sommet (DQS).** Les signes des quaternions duaux étaient alignés sur la première influence, même quand son poids valait 0. Avec un os inutilisé tourné de 175° en tête de liste, un sommet partait de l’autre côté du personnage. C’est maintenant l’influence de plus fort poids qui décide, sur CPU, dans les shaders et dans le module Slang. Un sommet dont la première influence est la plus lourde garde exactement son résultat : rien ne change pour un maillage aux poids triés. Un asset DQS préparé sur un maillage aux poids non triés mérite un nouveau bake : ses corrections ont pu apprendre le mauvais mélange.
- **B2, une sauvegarde ratée ne supprime plus l’ancien fichier.** `saveAsset` supprimait la destination quand le renommage échouait, puis réessayait ; si un programme tenait le fichier temporaire, l’ancien `.cynsd` était perdu. La destination est maintenant remplacée en une seule étape, et aucun fichier temporaire ne reste. Plusieurs threads ou programmes peuvent enregistrer au même endroit, et un nom hors de la page de codes du système ne lève plus d’exception. `writeObj` enregistre de la même façon. **CyNNL 0.4.2 ou plus récent est nécessaire** (0.4.0 avant) : la sauvegarde est celle qu’il partage.
- **A2, positions de l’image précédente, pour les vecteurs de mouvement.** Nouvelle option de la session Vulkan, désactivée par défaut : avec `VkNsdSessionCreateInfo::previousPositions`, `VertexLayout::previousStride` et `InstanceOutput::previousPositions`, la passe écrit aussi la position de chaque sommet dans la pose précédente, donnée par `setInstancePreviousPose` (ou `setInstancePreviousFeatures`). Elle remplit un buffer de sommets entrelacé ou un buffer `float3` / `float4` séparé. La base n’est lue qu’une fois pour les deux poses : environ 0,035 ms de plus pour 16 personnages de 50 000 sommets sur une RTX 3090 (`cynsd-bench --previous`). Avec l’option, `coefficientBuffer()` contient deux lignes par instance, la courante puis la précédente. Sur CPU, évaluer la pose précédente en ne demandant que les positions. Deux programmes SPIR-V sont nouveaux (`cynsd_deform_previous`, `cynsd_residual_previous`) et des mots réservés des push constants servent maintenant : un moteur qui fournit son propre SPIR-V doit le mettre à jour **en même temps que** le code C++. `VertexLayout` et `InstanceOutput` gagnent un champ à la fin ; les résultats sans l’option ne changent pas.
- **B3, un petit fichier ne demande plus des gigaoctets.** La taille d’un fichier du mode 2 ne dépend pas de son nombre de sommets : un fichier de quelques dizaines de Kio pouvait annoncer 4 milliards de sommets, et `CpuNsdSession::create` lançait alors `std::bad_alloc`. Un asset contient maintenant au plus `kMaxVertices` sommets (16 777 216), limite vérifiée par `NsdAsset::validate`, au chargement et au début d’un bake : **un asset plus grand est refusé** (`OutOfRange`). Un `activeVertexCount` plus grand que `vertexCount` est refusé avant toute allocation. Manquer de mémoire pendant une sauvegarde, un chargement, un bake ou la création d’une session renvoie maintenant le statut `OutOfRange` au lieu d’une exception. Le format de fichier ne change pas.
- **B4, les valeurs non finies et les poids de skinning faux sont refusés.** `Skeleton::create` acceptait une rotation de repos NaN et ne regardait pas les translations ; les poids n’étaient jamais vérifiés, et une somme de 0,9 rapprochait un sommet de l’origine de 10 % sans message. Maintenant `Skeleton::create` les refuse, `NsdAsset::validate` refuse une base PCA qui contient un NaN ou un infini, et `skinMesh`, `restSpaceDeltas`, `bakeDeformer`, la session CPU et `VkNsdSession::create` refusent des poids non finis ou dont la somme n’est pas 1 à 0,001 près (`InvalidArgument`, avec le sommet). **Un moteur dont les poids sont sur 8 bits ou réduits à quatre influences doit d’abord appeler la nouvelle fonction `normalizeSkinWeights`** ; `checkSkinWeights` est publique aussi. Les résultats d’un maillage valide ne changent pas ; la vérification coûte environ 0,04 ms par appel CPU pour 50 000 sommets, et rien par image sur GPU.

## Problèmes et références

Aucune liste de bugs détaillée par livraison n’est maintenue ici. Consulter le [suivi des problèmes](https://github.com/MrMybal/CyNSD/issues) et le [guide de dépannage](Documentation/Documentation.html#/fr/troubleshooting) pour les difficultés d’intégration.

[README](README.fr.md) · [English](VERSION.md) · [Manuel](Documentation/Documentation.html#/fr/overview)
