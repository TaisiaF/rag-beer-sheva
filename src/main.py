import sys
import os

sys.path.append(
    os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..")
    )
)


from load_data import load_documents
from vector_store import index_documents
from evaluator import evaluate


def setup():
    docs = load_documents()
    index_documents(docs)



if __name__ == "__main__":
    setup()


    print("\nEvaluation:\n")

    evaluate()