import requests
from transformers import T5Tokenizer

# Load tokenizer once
tokenizer = T5Tokenizer.from_pretrained("flan_t5_medical_tf_-1e_4-800")

# TensorFlow Serving URL
TF_SERVING_URL = "http://localhost:8501/v1/models/flan_t5_savedmodel:predict"


def get_model_logits(
    encoder_input_ids,
    encoder_attention_mask,
    decoder_input_ids,
    decoder_attention_mask,
):

    payload = {
        "signature_name": "serving_default",
        "instances": [
            {
                "input_ids": encoder_input_ids,
                "attention_mask": encoder_attention_mask,
                "decoder_input_ids": decoder_input_ids,
                "decoder_attention_mask": decoder_attention_mask,
            }
        ],
    }

    response = requests.post(
        TF_SERVING_URL,
        json=payload,
    )

    if response.status_code != 200:
        raise Exception(f"TensorFlow Serving Error:\n{response.text}")

    output = response.json()

    predictions = output["predictions"][0]

    logits = predictions["logits"]

    return logits
