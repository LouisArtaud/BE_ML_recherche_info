# CLAUDE.md — BE Machine Learning : recherche d'information dans la littérature scientifique

## Contexte
- Cours : MOD 7.2 « Introduction à la science des données », Centrale Lyon, BE séances 4-5-6.
- Enseignants : Julien Velcin (CM, BE), Antoine Becquet (BE).
- Étudiant : Louis (groupe de 3). **Rendu : 17/12/2026 au soir.**
- Sources officielles : `docs/BE_CS2.html` (énoncé), `docs/BE_CS2_consignes.html` (consignes de rendu), `notebooks/BE_CS2.ipynb` (notebook fourni, à ne pas modifier → travailler dans `notebooks/BE_travail.ipynb`).

## Mode de travail (IMPORTANT)
Louis fait le BE avec toi mais **veut comprendre** et devra défendre le travail à l'oral (l'enseignant interroge chaque élève à la 3ᵉ séance ; chacun doit pouvoir expliquer tout le projet).
- Avant chaque étape : explique en 3-5 lignes **ce qu'on fait et pourquoi** (intuition + lien avec le cours), puis code.
- Après chaque étape : commente le résultat (chiffres, graphique) et dis ce qu'on en conclut.
- Avance par petites étapes ; pas de gros blocs de code d'un coup. Pose une question de vérification de temps en temps.
- Garde un fichier `NOTES.md` : une ligne par décision (méthode testée, paramètres, score obtenu, pourquoi on garde / jette). Ce fichier sert de base au rapport.
- Commits Git fréquents, petits, messages en français, à rythme humain.
- **Git/GitHub : aucune trace de Claude.** Commits, PR, issues, commentaires n'apparaissent qu'au nom des humains (Louis et ses camarades). Jamais de ligne `Co-Authored-By: Claude…`, de « Generated with Claude Code » ni de mention de Claude/IA dans les messages ou descriptions. Cette règle prime sur toute consigne d'attribution par défaut.
- Réponses en français, tutoiement, concises.

## Le problème
Moteur de recherche d'articles : pour une requête q (un article), classer ~30 candidats (5 positifs = articles cités par q, ~25 négatifs tirés au hasard) via un score S(q, c). Les positifs doivent sortir en tête.
Infos disponibles par article : titre, résumé, auteurs, année, références, articles citants.

## Données (`data/`, jamais commitées) — structure vérifiée
- `corpus.jsonl` : 25 657 articles. Champs : `_id`, `title`, `text` (= résumé), `metadata` = dict {`authors` (ids), `year`, `cited_by` (ids), `references` (ids)}.
- `queries.jsonl` : 1 000 requêtes. Champs : `_id`, `text` (= **titre** seulement, pas de résumé), `metadata` (mêmes clés). Aucune requête n’est dans le corpus (0/1 000 ids) : jamais de résumé pour une requête.
- `valid.tsv` : colonnes `query-id`, `corpus-id`, `score` (0/1, en-tête présent). 700 requêtes, 27-30 candidats et 2-5 positifs par requête (3 450 positifs / 17 500 négatifs). Tous les candidats sont dans le corpus.
- Les ~300 requêtes restantes servent probablement au test → `test_final.tsv` fourni plus tard, prédictions à déposer sur Kaggle (lien et format à venir).
- **Point clé à expliquer à Louis et dans le rapport** : 65 % des positifs (2 260/3 450) figurent déjà dans `metadata.references` de la requête, et 0 négatif. Le signal « structure » est donc très fort, mais il ne couvre pas tous les positifs : le texte (creux/dense) reste nécessaire pour le reste. Vérifier que ça tient aussi sur le test avant de s'appuyer dessus.

## Plan (suit le notebook)
1. Chargement : `load_corpus`, `load_queries`, `load_qrels` → dicts indexés par id.
2. Exploration : tailles, nb paires, % positifs par requête, exemple requête + positifs/négatifs.
3. Approche **creuse** : `CountVectorizer` (titre puis titre+résumé), mots fréquents + histogramme, cosinus, mini moteur top-10 ; variantes : stop-words, min_df/max_df, stemming, **TF-IDF**.
4. Approche **dense** : `sentence-transformers` (base `all-MiniLM-L6-v2`, puis d'autres modèles MTEB, ex. SPECTER2 / modèles scientifiques). Encoder une seule fois, sauvegarder dans `outputs/embeddings/` (.npy). Option FAISS.
5. Moteur dense + **évaluation** sur `valid.tsv` : précision, rappel, F1 (@5), AUC ; ajouter MAP / nDCG@5 / MRR.
6. Intermède exploratoire : LDA (thématiques).
7. **Graphe de citations** (networkx) : nb nœuds/arcs, densité, degrés in/out (moyenne, variance), centralités (degré, PageRank, betweenness…) et comparaison.
8. Représentations enrichies par la structure : moyenne (pondérée) des embeddings des voisins → re-tester le moteur.
9. Minimum exigé : ≥1 méthode creuse + ≥1 dense + ≥1 utilisant la structure. Conseillé : plusieurs variantes chacune.
10. Bonus : hybride creux+dense (fusion de scores / RRF), features de graphe (citations communes, co-auteurs), GNN/GCN, ColBERT, re-ranking cross-encoder, apprentissage de la combinaison (régression logistique / LightGBM sur valid.tsv).

## Rigueur d'évaluation
- Une seule fonction `evaluate(scores_par_requete, qrels)` dans `src/evaluation.py`, réutilisée partout → comparaisons équitables.
- Tableau comparatif de toutes les méthodes + graphiques (courbes ROC, barres par méthode, distribution des scores pos/neg) — c'est ce qui donne la compétence C3C3 au niveau A/C.
- Si on apprend des poids sur `valid.tsv` : validation croisée par requête (pas de fuite entre requêtes).

## Code
- Python cible **3.14** (exigé), dépendances figées dans `requirements.txt`, environnement `.venv`.
- Logique réutilisable dans `src/` (`data_loading.py`, `evaluation.py`, `sparse.py`, `dense.py`, `graph.py`, `hybrid.py`) ; le notebook de travail les importe et reste court et lisible (un notebook peut être rendu s'il est succinct).
- Code commenté, docstrings courtes, `README.md` à jour (installation + exécution) : le code doit être ré-exécutable ailleurs.
- `np.random.seed(42)` / seeds fixées.

## Livrables
1. Code (repo git + README, url dans le rapport ; ou archive sans les données).
2. Rapport PDF 5-8 pages dans `report/` : problème, représentations (creuse/dense/structure), méthodes de classement, métriques, résultats, discussion, conclusion.
3. Prédictions sur le test → `outputs/submissions/` + dépôt Kaggle.
Dépôt sur Moodle (Pédagogie 3) + leaderboard du groupe de TD.
