def build_prompt(
    query,
    retrieved_context,
    condition_context,
):
    """
    Builds prompt closely matching the FLAN-T5 fine-tuning format.

    Args:
        query             : raw user query
        retrieved_context : list of retrieved docs from FAISS
        condition_context : string from symptom classifier
                            e.g. "The predicted condition is: migraine (confidence: 87%)"
                            or   "Possible conditions: dengue, malaria, typhoid."
    """

    # -----------------------------------
    # CONTEXT BLOCK
    # Keep concise — model has MAX_INPUT_LENGTH = 256 tokens
    # -----------------------------------

    context_block = "\n".join([f"- {doc}" for doc in retrieved_context])

    # -----------------------------------
    # INSTRUCTION
    # Stays close to HealthCareMagic training instruction
    # Adds condition + context minimally
    # -----------------------------------

    instruction = (
        "If you are a doctor, please answer the medical questions "
        "based on the patient's description and the provided context.\n\n"
        f"{condition_context}\n\n"
        f"Relevant Medical Context:\n{context_block}"
    )

    # -----------------------------------
    # FINAL PROMPT
    # Matches fine-tuning format exactly:
    # "You are a medical assistant.\n\n{instruction}\n\nMedical Question: {query}"
    # -----------------------------------

    prompt = (
        f"You are a medical assistant.\n\n"
        f"{instruction}\n\n"
        f"Medical Question: {query}"
    )

    return prompt
