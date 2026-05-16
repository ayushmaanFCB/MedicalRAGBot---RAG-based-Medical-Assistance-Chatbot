"""
This script evaluates the end-to-end performance of the RAG pipeline,
specifically focusing on the quality of the generated text.

It calculates three key metrics:
- ROUGE: Measures the overlap of n-grams between the generated and reference answers.
- BERTScore: Measures the semantic similarity between the generated and reference answers.
- BLEU: Measures the precision of n-gram overlap.

---
!! IMPORTANT PREREQUISITES !!
---
1.  **Install necessary libraries:**
    You must install the 'evaluate' library and the specific metric packages.
    ```
    pip install evaluate rouge_score bert_score sacrebleu nltk
    ```

2.  **TensorFlow Serving Must Be Running:**
    This script calls the `rag_pipeline` function from `tensorflow_server.py`,
    which sends a request to a TensorFlow Serving instance. You MUST ensure
    that your TF Serving container/process for the T5 model is running at
    `http://localhost:8501` BEFORE running this script. Otherwise, it will fail.
"""
import json
import evaluate
from tqdm import tqdm

# Import the full pipeline and corpus from your tensorflow_server script
from tensorflow_server import rag_pipeline, corpus

# --- Configuration ---
# The evaluation set with paraphrased questions
EVAL_FILE_PATH = "data/knowledge/retriever_evaluation_set.json"
# The full, original dataset to get the ground-truth answers
SOURCE_DATA_FILE = "data/knowledge/HealthCareMagic-100k.json"


if __name__ == "__main__":
    # --- 1. Load Datasets ---
    print(f"Loading evaluation questions from {EVAL_FILE_PATH}...")
    with open(EVAL_FILE_PATH, "r") as f:
        evaluation_dataset = json.load(f)

    print(f"Loading source data from {SOURCE_DATA_FILE} to get reference answers...")
    with open(SOURCE_DATA_FILE, "r") as f:
        full_data = json.load(f)
    
    print(f"Loaded {len(evaluation_dataset)} evaluation samples.")

    # --- 2. Generate Predictions and Collect References ---
    predictions = []
    references = []

    print("\nGenerating answers for the evaluation set...")
    # The tqdm library adds a progress bar, which is helpful as this will be slow.
    for item in tqdm(evaluation_dataset, desc="Evaluating Generator"):
        question = item["question"]
        relevant_doc_id = item["relevant_document_id"]

        try:
            # Get the model's generated answer by running the full RAG pipeline
            generated_answer = rag_pipeline(question=question, corpus=corpus)
            predictions.append(generated_answer)

            # Get the ground-truth answer from the original dataset
            ground_truth_answer = full_data[relevant_doc_id]["output"]
            references.append(ground_truth_answer)

        except Exception as e:
            print(f"\n--- ERROR ---")
            print(f"Failed to process question ID {relevant_doc_id}: '{question}'")
            print(f"Error: {e}")
            print("This might be because the TensorFlow Serving instance is not running.")
            print("---------------")
            # Decide if you want to stop or continue. We'll stop here.
            break

    if len(predictions) != len(evaluation_dataset):
        print("\nEvaluation stopped early due to an error. Metrics will not be calculated.")
    else:
        # --- 3. Calculate Metrics ---
        print("\nAll answers generated. Now calculating metrics...")

        # ROUGE Score
        rouge = evaluate.load('rouge')
        rouge_results = rouge.compute(predictions=predictions, references=references)

        # BERTScore
        bertscore = evaluate.load("bertscore")
        bert_results = bertscore.compute(
            predictions=predictions,
            references=references,
            lang="en"  # Specify the language
        )
        # Average the BERTScore results
        avg_bert_results = {
            "precision": sum(bert_results["precision"]) / len(bert_results["precision"]),
            "recall": sum(bert_results["recall"]) / len(bert_results["recall"]),
            "f1": sum(bert_results["f1"]) / len(bert_results["f1"]),
        }

        # BLEU Score
        bleu = evaluate.load('sacrebleu')
        bleu_results = bleu.compute(predictions=predictions, references=[[r] for r in references])


        # --- 4. Print Results ---
        print("\n--- Generator Evaluation Results ---")
        print("\nROUGE Scores:")
        for key, value in rouge_results.items():
            print(f"  {key}: {value*100:.2f}")

        print("\nBERTScore (Average):")
        for key, value in avg_bert_results.items():
            print(f"  {key}: {value:.4f}")
        
        print("\nBLEU Score:")
        print(f"  Score: {bleu_results['score']:.2f}")
        print("------------------------------------")
