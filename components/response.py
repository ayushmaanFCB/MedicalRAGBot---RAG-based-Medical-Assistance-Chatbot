import faiss
import numpy as np
import json

from sentence_transformers import SentenceTransformer

# Load retriever model
retriever_model = SentenceTransformer("all-MiniLM-L6-v2")

# Load FAISS index
index = faiss.read_index("data/FAISS/faiss_index.bin")

# Load corpus
with open(
    "data/embeddings/corpus.json",
    "r",
) as f:
    corpus = json.load(f)


def embed_question(question):

    question_embedding = retriever_model.encode(question)

    return np.array([question_embedding]).astype("float32")


def retrieve_documents(
    question,
    top_k=3,
):

    question_embedding = embed_question(question)

    distances, indices = index.search(
        question_embedding,
        top_k,
    )

    print(f"Distances: {distances}")
    print(f"Indices: {indices}")

    retrieved_docs = []

    for idx in indices[0]:

        retrieved_docs.append(corpus[idx])

    return retrieved_docs
