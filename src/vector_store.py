import chromadb
from chromadb.config import Settings
from embeddings import get_embedding

client = chromadb.Client(Settings(anonymized_telemetry=False))

collection = client.get_or_create_collection(
    name="beer_sheva_places"
)


def index_documents(documents):
    for doc in documents:
        embedding = get_embedding(doc["text"])

        collection.add(
            ids=[doc["id"]],
            embeddings=[embedding],
            documents=[doc["text"]],
            metadatas=[doc["metadata"]]
        )


def vector_search(query, top_k=5):
    query_embedding = get_embedding(query)

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k
    )

    formatted = []

    for i in range(len(results["ids"][0])):
        formatted.append({
            "id": results["ids"][0][i],
            "score": results["distances"][0][i],
            "metadata": results["metadatas"][0][i]
        })

    return formatted