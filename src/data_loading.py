import csv
import json
from pathlib import Path

# dossier data/ à la racine du projet (marche quel que soit l'endroit d'où on lance le code)
DATA_DIR = Path(__file__).parent.parent / "data"


def load_jsonl(path):
    # chaque ligne du fichier est un article au format json, on les range par identifiant
    docs = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            doc = json.loads(line)
            docs[doc["_id"]] = doc
    return docs


def load_corpus(path=DATA_DIR / "corpus.jsonl"):
    return load_jsonl(path)


def load_queries(path=DATA_DIR / "queries.jsonl"):
    return load_jsonl(path)


def load_qrels(path=DATA_DIR / "valid.tsv"):
    # qrels[requete][candidat] = 1 si le candidat est cité par la requête, 0 sinon
    qrels = {}
    with open(path, encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            q = row["query-id"]
            if q not in qrels:
                qrels[q] = {}
            qrels[q][row["corpus-id"]] = int(row["score"])
    return qrels


def load_paires(path=DATA_DIR / "test_final.tsv"):
    # comme load_qrels, mais sans les labels (le test n'en a pas) : paires[requete] = liste des candidats
    paires = {}
    with open(path, encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            q = row["query-id"]
            if q not in paires:
                paires[q] = []
            paires[q].append(row["corpus-id"])
    return paires
