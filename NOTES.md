# NOTES — journal des décisions

- 24/11 — Env : Python 3.14.10 (brew), deps figées dans requirements.txt, kernel « BE ML (.venv) ».
- 24/11 — Chargement : corpus/queries en dict {_id: doc} (accès O(1)), 0,5 s. 25 657 articles, 1 000 requêtes.
- 24/11 — Constat : 0/1 000 ids de requêtes présents dans le corpus → pour une requête on n'a que le titre (+ métadonnées), jamais le résumé. Asymétrie titre vs titre+résumé à gérer en creux/dense.
- 24/11 — Qrels (valid.tsv) : 700 requêtes, 20 950 paires, 27-30 candidats/requête, 3 450 positifs (16,5 %) ; 661 requêtes ont 5 positifs, 39 en ont 2-4 → les métriques @5 sont plafonnées <1 pour celles-ci.
- 06/12 — Fuite repérée : references(q) contient 65 % des positifs (0 négatif), q est dans cited_by de 68 % des positifs. On ne s'en sert pas pour classer (ça revient à lire la réponse), le graphe sera fait sans les liens requête-candidat.
- 06/12 — Métriques retenues : P/R/F1 au top 5 + AUC (celles du cours et de l'énoncé). Combinaison des méthodes par somme pondérée des scores.
- 06/12 — Étape 1 : data_loading.py simplifié (plus de docstrings ni defaultdict). Exploration dans le notebook : 20 950 paires, 16,5 % de positifs, 344 articles sans résumé (1,3 %, gardés tels quels), 300 requêtes sans annotation = test. Fuite remontrée dans le notebook (2 260 et 2 329 positifs sur 3 450, 0 et 1 négatif) ; les 300 requêtes de test ont aussi leurs références.
- 06/12 — Fusion du travail du groupe (moteur creux CountVectorizer sur titres, embeddings all-MiniLM-L6-v2) : dans le cadre du cours, repris et expliqué aux étapes 3-4. Push sur GitHub seulement à la fin du projet.
- 06/12 — Étape 2 : src/evaluation.py, evaluate(scores, qrels) → P@5, R@5, F1@5, AUC moyennées sur les 700 requêtes. P@5 = VP/5 (plafond 0,986 à cause des 39 requêtes à moins de 5 positifs), R@5 = VP/nb positifs (peut atteindre 1). AUC par requête (roc_auc_score) puis moyenne (§15.4).
- 06/12 — Base à battre, moteur au hasard seed 42 : P@5 0,152, R@5 0,154, F1@5 0,153, AUC 0,490. Sur 20 seeds : P@5 0,165 ± 0,006, AUC 0,499 ± 0,006 → un écart < 0,01 entre deux méthodes n'est pas significatif. Vérifs : moteur parfait AUC 1 / P@5 0,986, moteur inversé AUC 0.
- 06/12 — Étape 3 : src/sparse.py, sparse_scores(corpus, queries, qrels, vectorizer, resume, stem) → cosinus requête (titre) / candidat, vocabulaire et IDF appris sur le corpus seulement. Cellules creux des camarades simplifiées (fit_transform, plus de display_side_by_side).
- 06/12 — Creux, comptages, titre seul : P@5 0,459, AUC 0,717. Titre + résumé : 0,489 / 0,750 seulement, car le résumé amène surtout des mots-outils ; avec mots-outils retirés 0,588 / 0,799.
- 06/12 — min_df=2, max_df=0,5 : même score (0,587), vocabulaire divisé par 2 (max_df ne retire rien : « paper » est le plus répandu à 46 %). Bigrammes : 0,611, rien de plus pour 313 608 mots. sublinear_tf : +0,001, écarté.
- 06/12 — TF-IDF, titre + résumé : 0,613 / 0,807, mots-outils sans effet (l'IDF fait déjà le travail). Stemming Porter : +0,02 à +0,03 partout, vocabulaire -25 %.
- 06/12 — Meilleur creux gardé : TF-IDF + mots-outils + stemming, candidat titre + résumé : P@5 0,633, R@5 0,643, F1@5 0,637, AUC 0,821. Limite : 20 % des positifs ont un cosinus 0 (aucun mot commun), contre 58 % des négatifs.
