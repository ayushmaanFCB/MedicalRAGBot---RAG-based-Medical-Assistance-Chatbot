def build_prompt(question, retrieved_context):

    prompt = f"""
You are a helpful and professional medical assistant.

Use the provided context to answer the user's question clearly and accurately.

Context:
{retrieved_context}

Question:
{question}

Answer:
"""

    return prompt.strip()
