# Dépôt de recherche en machine learning

Ce dépôt est le point de départ du nouveau thème de recherche. Le thème et la question seront fixés avant de commencer une nouvelle implémentation. La dernière confirmation de l’ancien thème est conservée dans `results/`.

Le projet complet de stacking local a été transféré dans un dépôt séparé : [projetml-local-stacking-archive](https://github.com/ilyes-rhdi/projetml-local-stacking-archive) (privé). Il contient son historique, son code, ses tests, ses rapports et tous ses résultats bruts.

## Structure

- `docs/` : documents du cours et consignes de référence.
- `src/` : code du nouveau thème.
- `tests/` : tests du nouveau code.
- `reports/` : revue bibliographique, protocole et rapports d’analyse.
- `results/` : uniquement la confirmation expérimentale finale de V4; les résultats du nouveau thème y seront ajoutés après définition du protocole.

## Démarrer un nouveau thème

1. Écrire la question de recherche et la contribution envisagée dans `reports/`.
2. Vérifier les méthodes publiées les plus proches avant de revendiquer une nouveauté.
3. Définir les données, les baselines, les mesures et une validation sans fuite.
4. Implémenter le nouveau composant dans `src/` et ajouter ses tests dans `tests/`.
5. Enregistrer la configuration et les résultats pour rendre les expériences reproductibles.

`requirements.txt` contient l’environnement Python utilisé pour le travail précédent. Il pourra être ajusté lorsque le nouveau thème sera fixé.
