# Dernière expérience conservée — confirmation V4

Ce rapport conserve uniquement la dernière confirmation expérimentale du projet de stacking local. Le dépôt complet de l’ancien travail, avec les scripts, tous les tests et tous les résultats bruts, est archivé dans le dépôt privé [projetml-local-stacking-archive](https://github.com/ilyes-rhdi/projetml-local-stacking-archive).

## Question et protocole

La métrique V4 utilise les écarts d’erreur entre paires d’experts pour former le voisinage du stacking local. Elle est comparée au stacking global, au stacking local euclidien et à V1.

- 7 jeux : 5 jeux UCI et 2 simulations de contrôle.
- Validation externe : 5 plis × 3 répétitions; sélection interne sur 2 plis.
- 24 permutations pour V1 et V4, avec mêmes plis et experts.
- Les écarts de plis sont descriptifs; les plis de validation croisée ne sont pas indépendants.

## RMSE moyenne par jeu

| Jeu | Global | Local euclidien | V1 | V4 pairwise | Lecture de V4 |
|---|---:|---:|---:|---:|---|
| Simulation régionale + bruit | 1,6344 | 1,6334 | 1,6276 | **1,5573** | Gain sur le contrôle construit pour la spécialisation locale |
| Simulation homogène + bruit | 0,4975 | 0,4975 | 0,4975 | 0,4975 | Repli global; pas de dégradation |
| UCI CCPP | 3,3726 | 3,3720 | **3,3676** | 3,3726 | Repli global dans les 15 plis |
| UCI Student (math) | 1,6385 | 1,6378 | 1,6386 | 1,6384 | Écarts négligeables |
| UCI Bike Sharing quotidien | 651,65 | 644,42 | **643,87** | 645,07 | V4 perd face à V1 et au local euclidien |
| UCI Appliances Energy, échantillon de 3 000 lignes | 87,72 | 87,79 | 87,88 | 87,82 | Pas de gain convaincant |
| UCI Concrete Slump | 7,1879 | 7,1874 | 7,2056 | 7,1874 | V4 égale le local euclidien |

## Conclusion

V4 améliore nettement le contrôle synthétique régional et ne dégrade pas le contrôle homogène grâce au repli global. Son gain réel observé lors du criblage sur Bike ne se confirme pas : V4 obtient une RMSE de 645,07 contre 643,87 pour V1. Sur CCPP, V4 choisit le global dans les 15 plis.

Le temps cumulé mesuré sur 105 plis est de 4 866 s pour V4, 834 s pour V1 et 347 s pour le local euclidien. Ce temps inclut sélection, ajustement et prédiction; il ne mesure pas seulement la latence en production. Le découpage Bike était aléatoire et ne teste donc pas une prévision chronologique. Appliances est évalué sur un échantillon fixe de 3 000 lignes.

**Décision : ne pas retenir V4 comme contribution principale.** Cette confirmation n’établit pas simultanément une nouveauté défendable et un gain reproductible sur les jeux réels. Les données et analyses détaillées restent dans le dépôt d’archive indiqué en haut.
