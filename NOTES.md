# NOTES — journal des décisions

- 24/11 — Env : Python 3.14.10 (brew), deps figées dans requirements.txt, kernel « BE ML (.venv) ».
- 24/11 — Chargement : corpus/queries en dict {_id: doc} (accès O(1)), 0,5 s. 25 657 articles, 1 000 requêtes.
- 24/11 — Constat : 0/1 000 ids de requêtes présents dans le corpus → pour une requête on n'a que le titre (+ métadonnées), jamais le résumé. Asymétrie titre vs titre+résumé à gérer en creux/dense.
