import requests
import numpy as np

from transformers import AutoTokenizer
from scipy.special import softmax

# ---------------------------------------------------
# LOAD TOKENIZER
# ---------------------------------------------------

print("\nLoading tokenizer...\n")

tokenizer = AutoTokenizer.from_pretrained("Zabihin/Symptom_to_Diagnosis")

# ---------------------------------------------------
# LABEL MAPPING
# Matches model's id2label exactly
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
# REAL-LIFE TEST CASES
# Covers all 22 conditions + ambiguous/vague queries
# ---------------------------------------------------

queries = [
    # --- RESPIRATORY ---
    "I have been sneezing a lot, my nose is runny and my eyes are itchy.",  # allergy
    "I have wheezing, chest tightness and difficulty breathing since last night.",  # bronchial asthma
    "I have high fever, chills, cough with mucus and chest pain.",  # pneumonia
    # --- SKIN ---
    "I have red itchy blisters all over my body and mild fever.",  # chicken pox
    "I have scaly red patches on my skin that are very itchy.",  # psoriasis
    "I have a skin rash with small fluid filled blisters and itching.",  # impetigo / fungal
    "I have itching, redness and a ring shaped rash on my skin.",  # fungal infection
    # --- NEUROLOGICAL ---
    "I have a severe throbbing headache on one side with nausea and light sensitivity.",  # migraine
    "I have neck pain, stiffness and numbness in my arms and fingers.",  # cervical spondylosis
    # --- METABOLIC / SYSTEMIC ---
    "I feel very thirsty all the time, urinate frequently and feel fatigued.",  # diabetes
    "I have persistent high blood pressure readings and frequent headaches.",  # hypertension
    "I have yellowing of skin and eyes, dark urine and fatigue.",  # jaundice
    # --- GASTROINTESTINAL ---
    "I have burning sensation in my chest after eating and frequent acid burps.",  # GERD
    "I have stomach pain, nausea and black stools.",  # peptic ulcer
    "I have pain and burning while urinating with frequent urge to urinate.",  # UTI
    # --- VECTOR BORNE / INFECTIOUS ---
    "I have sudden high fever, severe headache and joint pain since 3 days.",  # dengue
    "I have high fever with chills that comes and goes every few hours.",  # malaria
    "I have high fever, weakness, stomach pain and rose colored spots on my body.",  # typhoid
    # --- JOINT / VASCULAR ---
    "I have joint pain, swelling and stiffness especially in the morning.",  # arthritis
    "I have swollen painful veins in my legs and heaviness while standing.",  # varicose veins
    # --- DRUG / REACTION ---
    "I developed a rash and itching after starting a new medication.",  # drug reaction
    # --- COMMON COLD ---
    "I have a runny nose, sore throat, mild fever and body ache since yesterday.",  # common cold
    # --- AMBIGUOUS / TRICKY ---
    "I have fever and body pain.",  # vague — could be many
    "I don't feel well, I am tired and have a headache.",  # very vague
    "I have itching and redness on my skin.",  # ambiguous skin
    "I have chest pain and difficulty breathing.",  # could be asthma/pneumonia
]

# ---------------------------------------------------
# CONFIG
# ---------------------------------------------------

CONFIDENCE_THRESHOLD = 0.50
TF_SERVING_URL = "http://localhost:8501/v1/models/symptom_classifier:predict"

# ---------------------------------------------------
# HELPER: Run inference via TF Serving
# ---------------------------------------------------


def classify_symptom(query: str) -> dict:
    """
    Sends query to TF Serving symptom classifier.
    Returns top predicted diagnosis and top 3 probabilities.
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
        response = requests.post(TF_SERVING_URL, json=payload, timeout=10)
        result = response.json()
    except Exception as e:
        return {
            "error": str(e),
            "predicted": "unknown",
            "confidence": 0.0,
            "top3": [],
            "low_confidence": True,
        }

    if "outputs" not in result:
        return {
            "error": result,
            "predicted": "unknown",
            "confidence": 0.0,
            "top3": [],
            "low_confidence": True,
        }

    logits = np.array(result["outputs"])  # shape: [1, 22]
    probs = softmax(logits[0])  # shape: [22]

    # Top 3 predictions
    top3_indices = np.argsort(probs)[::-1][:3]
    top3 = [(ID2LABEL[int(i)], float(probs[i])) for i in top3_indices]

    predicted_label = top3[0][0]
    confidence = top3[0][1]

    return {
        "predicted": predicted_label,
        "confidence": confidence,
        "top3": top3,
        "low_confidence": confidence < CONFIDENCE_THRESHOLD,
    }


# ---------------------------------------------------
# RUN TESTS
# ---------------------------------------------------

print("=" * 70)
print("SYMPTOM CLASSIFIER — REAL LIFE TEST SCENARIOS")
print(f"Confidence Threshold : {CONFIDENCE_THRESHOLD}")
print(f"TF Serving URL       : {TF_SERVING_URL}")
print(f"Total Test Cases     : {len(queries)}")
print("=" * 70)

high_conf = 0
low_conf = 0
errors = 0

for test_id, query in enumerate(queries, start=1):

    print(f"\n[TEST {test_id:02d}] {query}")
    print("-" * 60)

    result = classify_symptom(query)

    if "error" in result and result["predicted"] == "unknown":
        print(f"  ❌ Error: {result['error']}")
        errors += 1
        continue

    # Top 3
    for rank, (label, score) in enumerate(result["top3"], start=1):
        marker = "◀" if rank == 1 else " "
        print(f"  #{rank} {label:<35} {score:.4f}  {marker}")

    flag = "⚠️  LOW CONFIDENCE" if result["low_confidence"] else "✅"
    print(f"\n  Predicted : {result['predicted']}")
    print(f"  Confidence: {result['confidence']:.4f}  {flag}")

    if result["low_confidence"]:
        low_conf += 1
    else:
        high_conf += 1

# ---------------------------------------------------
# SUMMARY
# ---------------------------------------------------

print("\n" + "=" * 70)
print("TEST SUMMARY")
print("=" * 70)
print(f"  Total queries      : {len(queries)}")
print(f"  High confidence ✅ : {high_conf}")
print(f"  Low confidence  ⚠️  : {low_conf}")
print(f"  Errors          ❌ : {errors}")
print("=" * 70)
