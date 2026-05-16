import time
import numpy as np

from transformers import T5Tokenizer

from components.tf_serving_generator import (
    get_model_logits,
)

# ---------------------------------------------------
# Load tokenizer once
# ---------------------------------------------------

tokenizer = T5Tokenizer.from_pretrained("flan_t5_medical_tf_-1e_4-800")

# ---------------------------------------------------
# Streaming Decoder
# ---------------------------------------------------


def generate_text_from_tf_serving(
    prompt,
    max_new_tokens=32,
):

    print("\nEncoding Prompt...\n")

    # Smaller encoder input = MUCH faster
    encoder_encoding = tokenizer(
        prompt,
        return_tensors="np",
        truncation=True,
        padding=True,
        max_length=128,
    )

    encoder_input_ids = encoder_encoding["input_ids"][0].tolist()

    encoder_attention_mask = encoder_encoding["attention_mask"][0].tolist()

    print(f"Encoder Input Length: " f"{len(encoder_input_ids)}")

    # ---------------------------------------------------
    # Decoder starts with PAD token
    # ---------------------------------------------------

    decoder_input_ids = [tokenizer.pad_token_id]

    generated_tokens = []

    print("\nAssistant: ", end="", flush=True)

    total_start = time.time()

    # ---------------------------------------------------
    # Autoregressive Generation Loop
    # ---------------------------------------------------

    for step in range(max_new_tokens):

        step_start = time.time()

        decoder_attention_mask = [1] * len(decoder_input_ids)

        # ---------------------------------------------------
        # TensorFlow Serving Call
        # ---------------------------------------------------

        logits = get_model_logits(
            encoder_input_ids=encoder_input_ids,
            encoder_attention_mask=encoder_attention_mask,
            decoder_input_ids=decoder_input_ids,
            decoder_attention_mask=decoder_attention_mask,
        )

        latency = time.time() - step_start

        logits = np.array(logits)

        # Last token logits
        next_token_logits = logits[0][-1]

        # Greedy decoding
        next_token_id = int(np.argmax(next_token_logits))

        print(f"\nGenerated Token ID: {next_token_id}")

        raw_token = tokenizer.decode(
            [next_token_id],
            skip_special_tokens=False,
        )

        print(f"Raw Token: {repr(raw_token)}")

        # Stop at EOS
        if next_token_id == tokenizer.eos_token_id:
            break

        generated_tokens.append(next_token_id)

        decoder_input_ids.append(next_token_id)

        # ---------------------------------------------------
        # Stream token immediately
        # ---------------------------------------------------

        token_text = tokenizer.decode(
            [next_token_id],
            skip_special_tokens=True,
        )

        print(
            token_text,
            end="",
            flush=True,
        )

        # Optional latency display
        print(
            f"",
            end="",
            flush=True,
        )

    total_time = time.time() - total_start

    generated_text = tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True,
    )

    print("\n")

    print(f"Generation Completed " f"in {total_time:.2f} sec")

    print(f"Generated {len(generated_tokens)} tokens")

    if len(generated_tokens) > 0:
        print(
            f"Average Token Latency: "
            f"{total_time / len(generated_tokens):.2f} sec/token"
        )

    return generated_text
