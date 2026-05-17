from transformers import (
    TFT5ForConditionalGeneration,
    T5Tokenizer,
)

import tensorflow as tf

MODEL_NAME = "flan_t5_medical_tf_1e_4_800"

print("\nLoading FLAN-T5 model...\n")

tokenizer = T5Tokenizer.from_pretrained(MODEL_NAME)

model = TFT5ForConditionalGeneration.from_pretrained(MODEL_NAME)

print("FLAN-T5 model loaded successfully.\n")


def generate_response(
    prompt,
    max_new_tokens=64,
):

    inputs = tokenizer(
        prompt,
        return_tensors="tf",
        truncation=True,
        max_length=512,
    )

    outputs = model.generate(
        input_ids=inputs.input_ids,
        attention_mask=inputs.attention_mask,
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=0.7,
        top_p=0.9,
        repetition_penalty=1.2,
        no_repeat_ngram_size=3,
    )

    response = tokenizer.decode(
        outputs[0],
        skip_special_tokens=True,
    )

    return response
