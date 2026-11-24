# BE MOD 7.2 — Recherche d'information dans la littérature scientifique

Moteur qui, pour un article requête, classe ~30 candidats pour retrouver les 5 articles qu'il cite.

## Installation
```bash
python3.14 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
Placer `corpus.jsonl`, `queries.jsonl`, `valid.tsv` (archive `dataset_BE2.zip`) dans `data/`.

## Structure
- `docs/` : énoncé et consignes
- `notebooks/` : notebook fourni + notebook de travail
- `src/` : code réutilisable (chargement, évaluation, méthodes)
- `outputs/` : embeddings, soumissions
- `report/` : rapport PDF
