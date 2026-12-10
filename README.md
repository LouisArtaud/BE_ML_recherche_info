# BE MOD 7.2 — Recherche d'information dans la littérature scientifique

Moteur qui, pour un article requête, classe ~30 candidats pour retrouver les 5 articles qu'il cite.

## Installation
Python **3.14** requis (sur macOS : `brew install python@3.14`).

Automatique (range les fichiers de `~/Downloads`, crée `.venv`, installe les dépendances et le kernel Jupyter « BE ML (.venv) ») :
```bash
./setup.sh
```
Ou à la main :
```bash
python3.14 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m ipykernel install --user --name be-ml --display-name "BE ML (.venv)"
```
Placer `corpus.jsonl`, `queries.jsonl`, `valid.tsv` (archive `dataset_BE2.zip`) dans `data/`.

## Exécution
Ouvrir `notebooks/BE_travail.ipynb` avec le kernel « BE ML (.venv) » et exécuter les cellules dans l'ordre.

Au premier lancement, les modèles sentence-transformers sont téléchargés depuis Hugging Face et les embeddings du corpus sont calculés puis enregistrés dans `outputs/embeddings/` (fichiers `.npy`, non versionnés). Ça prend une dizaine de minutes en tout ; les lancements suivants rechargent simplement les fichiers. La partie thématique (LDA, 3 modèles) ajoute environ 2 min et la partie 8 (moyenne des voisins, une cinquantaine de variantes) environ 1 min, la combinaison des scores (partie 10) une vingtaine de secondes : le notebook complet tourne en 5 min environ une fois les embeddings en cache.

## Prédictions sur le test
Placer `test_final.tsv` et `sample_submission.csv` dans `data/`, puis exécuter la partie 11 du notebook : le graphe est reconstruit sans les liens entre les requêtes (validation et test) et leurs candidats, et les prédictions du moteur retenu sont écrites au format Kaggle (`RowId`, `query-id`, `corpus-id`, `score`) dans `outputs/submissions/` :
- `best_comb_auc.csv` : le score continu du moteur, c'est le fichier déposé (le leaderboard est noté avec l'AUC) ;
- `best_comb.csv` : la même chose en 0/1 (1 pour les 5 premiers candidats de chaque requête).

`python -m src.soumission_auc` (depuis la racine, environ 1 min) refait le fichier déposé et compare, sur la validation, l'AUC des 0/1, du score centré-réduit et du score brut.

## Structure
- `docs/` : énoncé et consignes
- `notebooks/` : notebook fourni + notebook de travail
- `src/` : code réutilisable (chargement, évaluation, méthodes)
- `outputs/` : embeddings, soumissions
- `report/` : rapport PDF
