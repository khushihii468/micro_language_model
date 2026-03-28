import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import tokenizer_from_json


BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "micro_lm.keras"
TOKENIZER_PATH = ARTIFACTS_DIR / "tokenizer.json"
META_PATH = ARTIFACTS_DIR / "metadata.json"


def load_artifacts():
    if not MODEL_PATH.exists() or not TOKENIZER_PATH.exists() or not META_PATH.exists():
        raise FileNotFoundError(
            "Model artifacts are missing. Run train.py before predict.py."
        )

    model = tf.keras.models.load_model(MODEL_PATH)
    tokenizer = tokenizer_from_json(TOKENIZER_PATH.read_text(encoding="utf-8"))
    metadata = json.loads(META_PATH.read_text(encoding="utf-8"))
    return model, tokenizer, metadata["max_sequence_len"]


def index_to_word(tokenizer, token_index: int) -> str:
    return tokenizer.index_word.get(token_index, "<unknown>")


def next_word_distribution(model, tokenizer, max_sequence_len: int, seed_text: str):
    sequence = tokenizer.texts_to_sequences([seed_text.lower()])[0]
    if not sequence:
        return None

    padded = pad_sequences([sequence], maxlen=max_sequence_len - 1, padding="pre")
    return model.predict(padded, verbose=0)[0]


def sample_word(probabilities, tokenizer, top_k: int = 5, temperature: float = 1.0) -> str:
    if probabilities is None:
        return "<unknown>"

    clipped = np.asarray(probabilities, dtype=np.float64)
    clipped = np.maximum(clipped, 1e-9)
    adjusted = np.log(clipped) / max(temperature, 1e-6)
    adjusted = np.exp(adjusted - np.max(adjusted))
    adjusted = adjusted / adjusted.sum()

    candidate_indices = np.argsort(adjusted)[-top_k:]
    candidate_probs = adjusted[candidate_indices]
    candidate_probs = candidate_probs / candidate_probs.sum()
    sampled_index = int(np.random.choice(candidate_indices, p=candidate_probs))
    return index_to_word(tokenizer, sampled_index)


def predict_next_word(model, tokenizer, max_sequence_len: int, seed_text: str) -> str:
    probabilities = next_word_distribution(model, tokenizer, max_sequence_len, seed_text)
    if probabilities is None:
        return "<unknown>"
    predicted_index = int(np.argmax(probabilities))
    return index_to_word(tokenizer, predicted_index)


def generate_text(
    model,
    tokenizer,
    max_sequence_len: int,
    seed_text: str,
    steps: int = 3,
    top_k: int = 5,
    temperature: float = 0.9,
) -> str:
    generated = seed_text.strip().lower()
    for _ in range(steps):
        probabilities = next_word_distribution(model, tokenizer, max_sequence_len, generated)
        next_word = sample_word(probabilities, tokenizer, top_k=top_k, temperature=temperature)
        if next_word == "<unknown>":
            break
        generated = f"{generated} {next_word}"
    return generated


def main():
    model, tokenizer, max_sequence_len = load_artifacts()

    print("Micro Language Model Demo")
    print("Type a university-related phrase. Press Enter on an empty line to stop.")

    while True:
        seed_text = input("\nInput: ").strip()
        if not seed_text:
            break

        next_word = predict_next_word(model, tokenizer, max_sequence_len, seed_text)
        generated = generate_text(model, tokenizer, max_sequence_len, seed_text, steps=3)
        print(f"Next word: {next_word}")
        print(f"Generated text: {generated}")


if __name__ == "__main__":
    main()
