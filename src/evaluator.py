import pandas as pd
from tabulate import tabulate

from vector_store import vector_search
from hybrid_search import hybrid_search
from reranker import rerank


hard_queries = [
    "מקום שקט ללמוד בו עם קפה טוב בלי מוזיקה רועשת",

    "בר עם אווירה טובה אבל שלא עמוס מדי ומתאים לדייט",

    "מסעדה טבעונית עם מקום לשבת ולעבוד עם לפטופ"
]


def evaluate():
    rows = []

    for query in hard_queries:

        vector_results = vector_search(query, top_k=5)

        hybrid_results = hybrid_search(query, top_k=5)

        reranked_results = rerank(
            query,
            hybrid_results
        )

        vector_top = vector_results[0]["metadata"]["name"]

        reranked_top = reranked_results[0]["metadata"]["name"]

        rows.append({
            "Query": query,
            "Vector Only": vector_top,
            "After Reranking": reranked_top
        })

    df = pd.DataFrame(rows)

    print(tabulate(df, headers="keys", tablefmt="grid"))