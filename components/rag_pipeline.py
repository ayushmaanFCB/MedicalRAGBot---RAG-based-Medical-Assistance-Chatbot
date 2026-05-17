from components.response import (
    retrieve_documents,
)

from components.prompt_builder import (
    build_prompt,
)

from components.flan_generator import (
    generate_response,
)

from components.tf_symptom_classifier import (
    classify_symptom,
)


def rag_pipeline(query):

    print("\n==============================")
    print(" MEDICAL AGENTIC RAG PIPELINE ")
    print("==============================\n")

    # -----------------------------------
    # STEP 1 — TF SERVING CLASSIFIER AGENT
    # -----------------------------------

    print("STEP 1: Symptom Classification Agent")
    print("-------------------------------------")

    classification = classify_symptom(query)

    print(f"Predicted Condition : {classification['condition']}")
    print(f"Confidence          : {classification['confidence']:.4f}")
    print(f"Low Confidence      : {classification['low_confidence']}")
    print(f"Top 3               : {classification['top3']}")
    print(f"Context             : {classification['condition_context']}")

    # -----------------------------------
    # STEP 2 — RETRIEVAL AGENT
    # -----------------------------------

    print("\nSTEP 2: Retrieval Agent")
    print("-----------------------")

    retrieved_context = retrieve_documents(query)

    print("\nRetrieved Context:\n")

    for idx, doc in enumerate(retrieved_context, start=1):
        print(f"Document {idx}:\n{doc}\n")

    # -----------------------------------
    # STEP 3 — PROMPT BUILDER AGENT
    # -----------------------------------

    print("\nSTEP 3: Prompt Builder Agent")
    print("----------------------------")

    final_prompt = build_prompt(
        query=query,
        retrieved_context=retrieved_context,
        condition_context=classification["condition_context"],
    )

    print("\nFinal Prompt:\n")
    print(final_prompt)

    # -----------------------------------
    # STEP 4 — GENERATION AGENT
    # -----------------------------------

    print("\nSTEP 4: FLAN-T5 Generation Agent")
    print("--------------------------------")

    response = generate_response(final_prompt)

    print("\nPipeline Completed Successfully.\n")

    return response
