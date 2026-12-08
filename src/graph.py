import networkx as nx


def build_graph(corpus, queries, paires):
    # un nœud par article (corpus + requêtes), un arc a -> b si a cite b
    # les citations sont dans deux champs : references (ce que j'ai cité) et cited_by (qui m'a cité)
    G = nx.DiGraph()
    G.add_nodes_from(corpus)
    G.add_nodes_from(queries)
    for a, doc in list(corpus.items()) + list(queries.items()):
        for b in doc["metadata"]["references"]:
            if b in G:  # on ignore les articles qu'on n'a pas dans les données
                G.add_edge(a, b)
        for b in doc["metadata"]["cited_by"]:
            if b in G:
                G.add_edge(b, a)

    # fuite : on enlève les liens entre une requête et ses propres candidats, dans les deux sens
    # (paires = qrels, ou les paires du test : on ne regarde que les candidats, pas les labels)
    for q, cands in paires.items():
        for c in cands:
            if G.has_edge(q, c):
                G.remove_edge(q, c)
            if G.has_edge(c, q):
                G.remove_edge(c, q)
    return G
