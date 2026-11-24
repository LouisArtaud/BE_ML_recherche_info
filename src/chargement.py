import json
import numpy as np
import networkx as nx
from collections import defaultdict, Counter
from typing import Dict, List, Tuple
import os
import pickle
from pathlib import Path
from sklearn.feature_extraction.text import CountVectorizer

# Dossier data/ calculé à partir de l'emplacement de ce fichier (src/../data)
# → le script marche quel que soit le dossier depuis lequel on le lance.
DATA_DIR = Path(__file__).resolve().parent.parent / "data"



def load_corpus(file_path: str | Path) -> Dict[str, Dict]:
    """
    TODO

    Load corpus data from JSONL file.
    Returns dictionary mapping document IDs to document data.
    """
    corpus = {}
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            doc = json.loads(line)
            corpus[doc["_id"]] = doc
    return corpus

def load_queries(file_path: str | Path) -> Dict[str, Dict]:
    """
    TODO

    Load query data from JSONL file.
    Returns dictionary mapping query IDs to query data.
    """
    queries = {}
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            query = json.loads(line)
            queries[query["_id"]] = query
    return queries

def load_qrels(file_path: str | Path) -> Dict[str, Dict[str, int]]:
    """
    TODO
    
    Load relevance judgments from TSV file.
    Returns dictionary mapping query IDs to candidate relevance scores.
    """
    qrels = {}
    with open(file_path, "r", encoding="utf-8") as f:
        next(f)  # Skip header line
        for line in f:
            query_id, doc_id, relevance = line.strip().split("\t")
            if query_id not in qrels:
                qrels[query_id] = {}
            qrels[query_id][doc_id] = int(relevance)
    return qrels

if __name__ == "__main__":
    corpus = load_corpus(DATA_DIR / "corpus.jsonl")
    queries = load_queries(DATA_DIR / "queries.jsonl")
    qrels = load_qrels(DATA_DIR / "valid.tsv")

    print(f"Loaded {len(corpus)} documents from corpus.")
    print(f"Loaded {len(queries)} queries.")
    print(f"Loaded relevance judgments for {len(qrels)} queries.")