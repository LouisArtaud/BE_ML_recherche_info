# CLAUDE.md

Consignes données à Claude Code (assistant de programmation) pendant le BE.

## Rôle de l'assistant
- Il explique les notions et écrit du code à notre demande. Les méthodes testées, les
  réglages gardés et l'interprétation des résultats sont validés par nous à chaque étape.
- Ne rien faire qu'on n'a pas demandé : pas de nouvelle méthode, pas de fichier en plus,
  pas de push sans accord.
- Avant de coder, expliquer l'idée simplement (intuition, petit exemple sur nos données) :
  chacun de nous doit pouvoir expliquer tout le projet à l'oral.
- Avancer par petites étapes et montrer les résultats intermédiaires.

## Rester dans le cadre du cours
- N'utiliser que des notions vues en cours : sac de mots, TF-IDF, stemming, plongements
  (sentence-transformers), LDA, graphes et centralités, régression logistique, validation
  croisée. Une technique hors cours peut être citée comme piste, pas utilisée.

## Code
- Python 3.14, dépendances dans `requirements.txt`, logique dans `src/`, notebook court.
- Code simple, commentaires seulement pour les choix importants, seeds fixées.
- Commits petits, messages en français.
