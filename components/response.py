import faiss
import numpy as np
import json

# Load the saved FAISS index
index = faiss.read_index("data/FAISS/faiss_index.bin")


# Encode the question to get its embedding
def embed_question(question, retriever_model):
    question_embedding = retriever_model.encode(question, convert_to_tensor=True)
    return question_embedding.cpu().numpy()


# Retrieve the top context
def retrieve_context(question_embedding, k=3):
    # question_embedding = np.array([question_embedding]).astype(
    #     "float32"
    # )  # Ensure it's 2D
    question_embedding = question_embedding.astype("float32").reshape(1, -1)
    distances, indices = index.search(question_embedding, k)

    print(f"Distances: {distances}")
    print(f"Indices: {indices}")

    return indices, distances


def generate_response(question, retrieved_context, tokenizer, model):
    # Prepare the input
    # input_text = f"Context: {retrieved_context} Question: {question}"
    input_text = (
        f"Answer the medical question based only on the context below.\n\n"
        f"Context: {retrieved_context}\n\n"
        f"Question: {question}\n\n"
        f"Answer:"
    )

    # Tokenize and pass to the model
    # input_ids = tokenizer(
    #     input_text, return_tensors="tf", padding=True, truncation=True, max_length=512
    # ).input_ids
    # outputs = model.generate(
    #     input_ids, max_length=200, num_beams=5, early_stopping=True
    # )

    encoded = tokenizer(
        input_text,
        return_tensors="tf",
        padding="max_length",
        truncation=True,
        max_length=512,
    )
    outputs = model.generate(
        input_ids=encoded.input_ids,
        attention_mask=encoded.attention_mask,
        max_length=200,
        min_length=50,
        num_beams=5,
        early_stopping=True,
        no_repeat_ngram_size=3,
    )
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)

    print(f"Model Output (Raw Tokens): {outputs}")

    print(f"Input Text: {input_text}")
    print(f"Input IDs: {encoded.input_ids}")

    # Decode the response
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return response
