import requests
import numpy as np

from transformers import AutoTokenizer
from scipy.special import softmax

# ---------------------------------------------------
# TOKENIZER
# ---------------------------------------------------

tokenizer = AutoTokenizer.from_pretrained("Zabihin/Symptom_to_Diagnosis")

# ---------------------------------------------------
# LABEL MAPPING
# ---------------------------------------------------

ID2LABEL = {
    0: "allergy",
    1: "arthritis",
    2: "bronchial asthma",
    3: "cervical spondylosis",
    4: "chicken pox",
    5: "common cold",
    6: "dengue",
    7: "diabetes",
    8: "drug reaction",
    9: "fungal infection",
    10: "gastroesophageal reflux disease",
    11: "hypertension",
    12: "impetigo",
    13: "jaundice",
    14: "malaria",
    15: "migraine",
    16: "peptic ulcer disease",
    17: "pneumonia",
    18: "psoriasis",
    19: "typhoid",
    20: "urinary tract infection",
    21: "varicose veins",
}

# ---------------------------------------------------
# CONFIG
# ---------------------------------------------------

CONFIDENCE_THRESHOLD = 0.50
TF_SERVING_URL = "http://localhost:8501/v1/models/symptom_classifier:predict"


# ---------------------------------------------------
# CLASSIFY SYMPTOM
# ---------------------------------------------------


def classify_symptom(query: str) -> dict:
    """
    Sends query to TF Serving symptom classifier.

    Returns:
        condition       : top predicted diagnosis label
        confidence      : probability of top prediction
        top3            : list of (label, score) for top 3
        low_confidence  : True if confidence < threshold
        condition_context: string ready to inject into prompt
    """

    encoded = tokenizer(
        query,
        return_tensors="np",
        truncation=True,
        padding="max_length",
        max_length=128,
    )

    payload = {
        "signature_name": "serving_default",
        "inputs": {
            "input_ids": encoded["input_ids"].tolist(),
            "attention_mask": encoded["attention_mask"].tolist(),
        },
    }

    try:
        response = requests.post(
            TF_SERVING_URL,
            json=payload,
            timeout=10,
        )
        result = response.json()
    except Exception as e:
        print(f"TF Serving error: {e}")
        return {
            "condition": "unknown",
            "confidence": 0.0,
            "top3": [],
            "low_confidence": True,
            "condition_context": "The condition could not be determined.",
        }

    if "outputs" not in result:
        print(f"Unexpected TF Serving response: {result}")
        return {
            "condition": "unknown",
            "confidence": 0.0,
            "top3": [],
            "low_confidence": True,
            "condition_context": "The condition could not be determined.",
        }

    logits = np.array(result["outputs"])  # shape: [1, 22]
    probs = softmax(logits[0])  # shape: [22]

    top3_indices = np.argsort(probs)[::-1][:3]
    top3 = [(ID2LABEL[int(i)], float(probs[i])) for i in top3_indices]

    condition = top3[0][0]
    confidence = top3[0][1]
    low_confidence = confidence < CONFIDENCE_THRESHOLD

    # Build context string for prompt builder
    if low_confidence:
        top3_labels = ", ".join([label for label, _ in top3])
        condition_context = (
            f"The condition is unclear. "
            f"Possible conditions based on symptoms: {top3_labels}."
        )
    else:
        condition_context = (
            f"The predicted condition based on symptoms is: {condition} "
            f"(confidence: {confidence:.0%})."
        )

    return {
        "condition": condition,
        "confidence": confidence,
        "top3": top3,
        "low_confidence": low_confidence,
        "condition_context": condition_context,
    }
