import json
import random
import torch
from transformers import PegasusForConditionalGeneration, PegasusTokenizer

# --- Configuration ---
# The full dataset from which the corpus was made
SOURCE_DATA_FILE = "../data/jsons/HealthCareMagic-100k.json"
# The new file we will create with paraphrased questions
EVAL_FILE_PATH = "data/knowledge/retriever_evaluation_set.json"
# The number of samples you want in your evaluation set
NUM_SAMPLES = 200
# The paraphrasing model to use
PARAPHRASE_MODEL_NAME = "tuner007/pegasus_paraphrase"


def get_paraphrase(input_text, model, tokenizer, device):
    """Generates a paraphrase for the given text."""
    batch = tokenizer([input_text], return_tensors="pt", padding="longest").to(device)

    generated_ids = model.generate(
        **batch, max_length=60, num_beams=5, num_return_sequences=1, temperature=1.5
    )

    paraphrased_texts = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)

    return paraphrased_texts[0]


if __name__ == "__main__":
    # --- 1. Load Paraphrasing Model ---
    print(f"Loading paraphrasing model: {PARAPHRASE_MODEL_NAME}...")
    # Use GPU if available, otherwise CPU
    device = "cuda" if torch.cuda.is_available() else "cpu"
    paraphrase_tokenizer = PegasusTokenizer.from_pretrained(PARAPHRASE_MODEL_NAME)
    paraphrase_model = PegasusForConditionalGeneration.from_pretrained(
        PARAPHRASE_MODEL_NAME
    ).to(device)
    print(f"Model loaded on device: {device}")

    # --- 2. Load Source Data ---
    print(f"Loading data from {SOURCE_DATA_FILE}...")
    with open(SOURCE_DATA_FILE, "r") as f:
        full_data = json.load(f)

    # --- 3. Generate Evaluation Set ---
    # Get a random sample of indices
    total_items = len(full_data)
    sample_indices = random.sample(range(total_items), NUM_SAMPLES)

    evaluation_set = []
    print(f"Generating {NUM_SAMPLES} paraphrased evaluation samples...")
    for i, index in enumerate(sample_indices):
        original_question = full_data[index]["input"]

        # Generate a paraphrase of the original question
        paraphrased_question = get_paraphrase(
            original_question, paraphrase_model, paraphrase_tokenizer, device
        )

        # The relevant document ID is the original index
        relevant_doc_id = index

        evaluation_set.append(
            {"question": paraphrased_question, "relevant_document_id": relevant_doc_id}
        )

        print(f"  Processed sample {i + 1}/{NUM_SAMPLES}")

    print(f"\nCreated an evaluation set with {len(evaluation_set)} samples.")

    # --- 4. Save the new evaluation set to a JSON file ---
    with open(EVAL_FILE_PATH, "w") as f:
        json.dump(evaluation_set, f, indent=2)

    print(f"Successfully saved the paraphrased evaluation set to {EVAL_FILE_PATH}")
    print("You can now use this file in the 'retriever_evaluator.py' script.")
