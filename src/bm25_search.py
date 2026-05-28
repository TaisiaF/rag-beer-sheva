from rank_bm25 import BM25Okapi
from load_data import load_documents

documents = load_documents()

tokenized_docs = [
    doc["text"].split()
    for doc in documents
]

bm25 = BM25Okapi(tokenized_docs)


def bm25_search(query, top_k=5):
    tokenized_query = query.split()

    scores = bm25.get_scores(tokenized_query)

    ranked = sorted(
        zip(documents, scores),
        key=lambda x: x[1],
        reverse=True
    )

    results = []

    for doc, score in ranked[:top_k]:
        results.append({
            "id": doc["id"],
            "score": score,
            "metadata": doc["metadata"]
        })

    return results