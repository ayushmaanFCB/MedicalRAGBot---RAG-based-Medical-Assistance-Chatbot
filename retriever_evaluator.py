"""
This script is for evaluating the retrieval component of a RAG pipeline.
It calculates two key metrics: Hit Rate and Mean Reciprocal Rank (MRR).

Metrics Explained:
- Hit Rate @k: The percentage of questions for which the correct document is found
             within the top-k retrieved documents.
- Mean Reciprocal Rank (MRR): The average of the reciprocal of the rank at which
                           the first correct document was retrieved. It rewards
                           retrievers that place the correct document higher up
                           in the ranking.

How to use this script:
1.  Prepare your evaluation dataset:
    - It should be a list of dictionaries.
    - Each dictionary must have a 'question' and a 'relevant_document_id' key.
    - The 'relevant_document_id' is the ID or index of the ground-truth document
      in your corpus that is relevant to the question.

2.  Ensure that your environment is set up with all the necessary libraries
    from your project's requirements.txt.
"""

import numpy as np
from sentence_transformers import SentenceTransformer
from components.response import embed_question, retrieve_context

# Load your retriever model once.
# This is loaded outside the function so it's not reloaded on every call.
retriever_model = SentenceTransformer("all-MiniLM-L6-v2")


def get_retrieved_documents(question, k):
    """
    This function uses the actual retrieval logic from your project.
    It embeds the question and uses it to search the FAISS index.
    """
    # 1. Embed the question
    question_embedding = embed_question(question, retriever_model)

    # 2. Retrieve the top-k document indices
    indices, distances = retrieve_context(question_embedding, k)

    # The 'indices' returned by retrieve_context is a 2D array,
    # so we take the first element.
    retrieved_ids = indices[0]

    print(f"Retrieving documents for question: '{question}'")
    print(f"Retrieved document IDs: {retrieved_ids}")

    return retrieved_ids.tolist()


def calculate_retrieval_metrics(evaluation_data, k):
    """
    Calculates and prints the Hit Rate and MRR for the retrieval component.

    Args:
        evaluation_data (list): A list of dictionaries, where each dictionary
                                has a 'question' and a 'relevant_document_id'.
        k (int): The number of top documents to consider for Hit Rate.
    """
    hits = 0
    reciprocal_ranks = []

    for item in evaluation_data:
        question = item["question"]
        relevant_doc_id = item["relevant_document_id"]

        # Get the top-k retrieved documents from your retrieval system
        retrieved_doc_ids = get_retrieved_documents(question, k)

        # Check for a hit
        if relevant_doc_id in retrieved_doc_ids:
            hits += 1
            # Calculate reciprocal rank
            rank = retrieved_doc_ids.index(relevant_doc_id) + 1
            reciprocal_ranks.append(1 / rank)
        else:
            reciprocal_ranks.append(0)

    hit_rate = (hits / len(evaluation_data)) * 100
    mrr = np.mean(reciprocal_ranks)

    print("\n--- Retrieval Evaluation Results ---")
    print(f"Hit Rate @{k}: {hit_rate:.2f}%")
    print(f"Mean Reciprocal Rank (MRR): {mrr:.4f}")
    print("------------------------------------")

    return hit_rate, mrr


if __name__ == "__main__":
    import json

    # --- Step 1: Load your evaluation dataset ---
    EVAL_FILE_PATH = "data/knowledge/retriever_evaluation_set.json"
    print(f"Loading evaluation dataset from {EVAL_FILE_PATH}...")
    with open(EVAL_FILE_PATH, "r") as f:
        evaluation_dataset = json.load(f)
    print(f"Loaded {len(evaluation_dataset)} evaluation samples.")

    # --- Step 2: Set the value of k ---
    # This is the number of top documents to check for the relevant document.
    K = 10

    # --- Step 3: Run the evaluation ---
    # The results will be printed to the console.
    calculate_retrieval_metrics(evaluation_dataset, k=K)
