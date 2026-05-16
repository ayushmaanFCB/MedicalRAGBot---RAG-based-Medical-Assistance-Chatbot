import json

from sentence_transformers import SentenceTransformer

from components.response import (
    retrieve_context,
    embed_question,
)

from components.prompt_builder import (
    build_prompt,
)

from components.tf_serving_decoder import (
    generate_text_from_tf_serving,
)

# Load retriever model
retriever_model = SentenceTransformer("all-MiniLM-L6-v2")

# Load corpus
with open(
    "data/embeddings/corpus.json",
    "r",
) as f:
    corpus = json.load(f)


def rag_pipeline(
    question,
    k=3,
):

    # Embed question
    question_embedding = embed_question(
        question,
        retriever_model,
    ).astype("float32")

    # Retrieve top-k documents
    indices, distances = retrieve_context(
        question_embedding=question_embedding,
        k=k,
    )

    print(f"Distances: {distances}")
    print(f"Indices: {indices}")

    retrieved_context = "\n\n".join(
        [f"Document {idx+1}: {corpus[i]}" for idx, i in enumerate(indices[0])]
    )

    print("\nRetrieved Context:\n")
    print(retrieved_context)

    # Build prompt
    prompt = build_prompt(
        question=question,
        retrieved_context=retrieved_context,
    )

    print("\nFinal Prompt:\n")
    print(prompt)

    # Generate answer
    generated_response = generate_text_from_tf_serving(
        prompt=prompt,
        max_new_tokens=64,
    )

    return generated_response
