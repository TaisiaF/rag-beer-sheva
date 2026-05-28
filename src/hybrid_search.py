from collections import defaultdict

from vector_store import vector_search
from bm25_search import bm25_search


def reciprocal_rank_fusion(results_lists, k=60):
    scores = defaultdict(float)

    for results in results_lists:
        for rank, item in enumerate(results):
            doc_id = item["id"]

            scores[doc_id] += 1 / (k + rank + 1)

    return scores


def hybrid_search(query, top_k=5):
    vector_results = vector_search(query, top_k=top_k)
    bm25_results = bm25_search(query, top_k=top_k)

    fused_scores = reciprocal_rank_fusion([
        vector_results,
        bm25_results
    ])

    combined = {}

    for result in vector_results + bm25_results:
        combined[result["id"]] = result

    ranked = sorted(
        combined.values(),
        key=lambda x: fused_scores[x["id"]],
        reverse=True
    )

    return ranked[:top_k]