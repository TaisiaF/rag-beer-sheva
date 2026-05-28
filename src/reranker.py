from sentence_transformers import CrossEncoder

cross_encoder = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)


def rerank(query, documents):
    pairs = []

    for doc in documents:
        text = f"""
        {doc['metadata']['name']}
        {doc['metadata']['description']}
        """

        pairs.append((query, text))

    scores = cross_encoder.predict(pairs)

    reranked = []

    for doc, score in zip(documents, scores):
        reranked.append({
            "score": float(score),
            "metadata": doc["metadata"]
        })

    reranked.sort(
        key=lambda x: x["score"],
        reverse=True
    )

    return reranked