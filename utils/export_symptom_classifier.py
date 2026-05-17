import tensorflow as tf

from transformers import (
    AutoTokenizer,
    TFAutoModelForSequenceClassification,
)

# -----------------------------------
# MODEL NAME
# -----------------------------------

MODEL_NAME = "Zabihin/Symptom_to_Diagnosis"

# -----------------------------------
# LOAD TOKENIZER
# -----------------------------------

print("\nLoading tokenizer...\n")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

# -----------------------------------
# LOAD TENSORFLOW MODEL
# NOTE: No from_pt=True needed — this model is TF native
# -----------------------------------

print(f"Loading TensorFlow model: {MODEL_NAME}...\n")

model = TFAutoModelForSequenceClassification.from_pretrained(MODEL_NAME)

print("Model loaded successfully.\n")

# -----------------------------------
# VERIFY MODEL CONFIG
# -----------------------------------

print("Number of labels:", model.config.num_labels)
print("\nLabel mapping (id2label):")
for idx, label in model.config.id2label.items():
    print(f"  {idx:>2} → {label}")
print()

# -----------------------------------
# BUILD MODEL WITH DUMMY INPUT
# -----------------------------------

print("Building model with dummy input...\n")

dummy_inputs = tokenizer(
    "I have a headache and fever since morning.",
    return_tensors="tf",
    padding="max_length",
    max_length=128,
    truncation=True,
)

outputs = model(
    input_ids=dummy_inputs["input_ids"],
    attention_mask=dummy_inputs["attention_mask"],
)

print(f"Logits shape verified: {outputs.logits.shape}")
print(f"Expected: (1, {model.config.num_labels})\n")

# -----------------------------------
# TF MODULE
# -----------------------------------


class SymptomClassifierModule(tf.Module):

    def __init__(self, model):
        super().__init__()
        self.model = model

    @tf.function(
        input_signature=[
            tf.TensorSpec(
                shape=[None, None],
                dtype=tf.int32,
                name="input_ids",
            ),
            tf.TensorSpec(
                shape=[None, None],
                dtype=tf.int32,
                name="attention_mask",
            ),
        ]
    )
    def serve(
        self,
        input_ids,
        attention_mask,
    ):
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )

        return {"logits": outputs.logits}


# -----------------------------------
# CREATE MODULE
# -----------------------------------

print("Creating TF Module...\n")

module = SymptomClassifierModule(model)

# -----------------------------------
# EXPORT PATH
# -----------------------------------

EXPORT_PATH = "symptom_classifier_tf_serving/1"

# -----------------------------------
# SAVE MODEL
# -----------------------------------

print(f"Exporting SavedModel to: {EXPORT_PATH}\n")

tf.saved_model.save(
    module,
    EXPORT_PATH,
    signatures={"serving_default": module.serve},
)

print("\nSymptom classifier TF Serving model exported successfully!")
print(f"SavedModel saved to: {EXPORT_PATH}")
print(f"\nTo serve with TF Serving Docker:")
print(f"  docker run -p 8501:8501 \\")
print(f"    -v $(pwd)/symptom_classifier_tf_serving:/models/symptom_classifier \\")
print(f"    -e MODEL_NAME=symptom_classifier \\")
print(f"    tensorflow/serving")
