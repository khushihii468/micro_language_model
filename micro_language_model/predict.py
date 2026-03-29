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
WEAK_TAIL_WORDS = {"and", "or", "to", "for", "of", "the"}


def load_artifacts():
    if not MODEL_PATH.exists() or not TOKENIZER_PATH.exists() or not META_PATH.exists():
        raise FileNotFoundError(
            "Model artifacts are missing. Run train.py before predict.py."
        )

    model = tf.keras.models.load_model(MODEL_PATH)
    tokenizer = tokenizer_from_json(TOKENIZER_PATH.read_text(encoding="utf-8"))
    metadata = json.loads(META_PATH.read_text(encoding="utf-8"))
    return (
        model,
        tokenizer,
        metadata["max_sequence_len"],
        metadata.get("start_token", "startseq"),
        metadata.get("end_token", "endseq"),
    )


def index_to_word(tokenizer, token_index: int) -> str:
    return tokenizer.index_word.get(token_index, "<unknown>")


def prepare_seed_text(seed_text: str, start_token: str) -> str:
    normalized = seed_text.lower().strip()
    if not normalized.startswith(start_token):
        normalized = f"{start_token} {normalized}".strip()
    return normalized


def next_word_distribution(model, tokenizer, max_sequence_len: int, seed_text: str):
    sequence = tokenizer.texts_to_sequences([seed_text])[0]
    if not sequence:
        return None

    padded = pad_sequences([sequence], maxlen=max_sequence_len - 1, padding="pre")
    return model.predict(padded, verbose=0)[0]


def sample_word(
    probabilities,
    tokenizer,
    banned_indices=None,
    top_k: int = 5,
    temperature: float = 1.0,
) -> str:
    if probabilities is None:
        return "<unknown>"

    clipped = np.asarray(probabilities, dtype=np.float64)
    clipped = np.maximum(clipped, 1e-9)
    valid_banned = {index for index in (banned_indices or set()) if index is not None and index >= 0}
    if valid_banned:
        clipped[list(valid_banned)] = 1e-12
    adjusted = np.log(clipped) / max(temperature, 1e-6)
    adjusted = np.exp(adjusted - np.max(adjusted))
    adjusted = adjusted / adjusted.sum()

    candidate_indices = np.argsort(adjusted)[-top_k:]
    candidate_probs = adjusted[candidate_indices]
    candidate_probs = candidate_probs / candidate_probs.sum()
    sampled_index = int(np.random.choice(candidate_indices, p=candidate_probs))
    return index_to_word(tokenizer, sampled_index)


def best_word(probabilities, tokenizer, banned_indices=None) -> str:
    if probabilities is None:
        return "<unknown>"

    clipped = np.asarray(probabilities, dtype=np.float64)
    clipped = np.maximum(clipped, 1e-9)
    valid_banned = {index for index in (banned_indices or set()) if index is not None and index >= 0}
    if valid_banned:
        clipped[list(valid_banned)] = 0.0
    best_index = int(np.argmax(clipped))
    return index_to_word(tokenizer, best_index)


def prediction_banned_indices(tokenizer, start_token: str, end_token: str, exclude_weak_words: bool = True):
    banned_words = {"<OOV>", start_token, end_token}
    if exclude_weak_words:
        banned_words.update(WEAK_TAIL_WORDS)
    return {
        tokenizer.word_index.get(word)
        for word in banned_words
        if tokenizer.word_index.get(word) is not None
    }


def top_predictions(probabilities, tokenizer, banned_indices=None, limit: int = 3):
    if probabilities is None:
        return []

    clipped = np.asarray(probabilities, dtype=np.float64)
    clipped = np.maximum(clipped, 1e-9)
    valid_banned = {index for index in (banned_indices or set()) if index is not None and index >= 0}
    if valid_banned:
        clipped[list(valid_banned)] = 0.0

    indices = np.argsort(clipped)[::-1]
    predictions = []
    for index in indices:
        word = index_to_word(tokenizer, int(index))
        if word == "<unknown>":
            continue
        predictions.append((word, float(clipped[index])))
        if len(predictions) == limit:
            break
    return predictions


def predict_next_word(model, tokenizer, max_sequence_len: int, seed_text: str, start_token: str, end_token: str) -> str:
    prepared_seed = prepare_seed_text(seed_text, start_token)
    probabilities = next_word_distribution(model, tokenizer, max_sequence_len, prepared_seed)
    if probabilities is None:
        return "<unknown>"
    banned = {
        *prediction_banned_indices(tokenizer, start_token, end_token, exclude_weak_words=True),
    }
    word = best_word(probabilities, tokenizer, banned_indices=banned)
    if word == end_token:
        return "<end>"
    return word


def predict_top_words(
    model,
    tokenizer,
    max_sequence_len: int,
    seed_text: str,
    start_token: str,
    end_token: str,
    limit: int = 3,
):
    prepared_seed = prepare_seed_text(seed_text, start_token)
    probabilities = next_word_distribution(model, tokenizer, max_sequence_len, prepared_seed)
    if probabilities is None:
        return []
    banned = prediction_banned_indices(tokenizer, start_token, end_token, exclude_weak_words=True)
    return top_predictions(probabilities, tokenizer, banned_indices=banned, limit=limit)


def generate_text(
    model,
    tokenizer,
    max_sequence_len: int,
    seed_text: str,
    start_token: str,
    end_token: str,
    steps: int = 2,
) -> str:
    generated = prepare_seed_text(seed_text, start_token)
    recent_words = generated.split()[-2:]
    banned = prediction_banned_indices(tokenizer, start_token, end_token, exclude_weak_words=False)
    for step in range(steps):
        probabilities = next_word_distribution(model, tokenizer, max_sequence_len, generated)
        for recent_word in recent_words:
            banned_index = tokenizer.word_index.get(recent_word)
            if banned_index is not None:
                banned.add(banned_index)
        candidates = top_predictions(probabilities, tokenizer, banned_indices=banned, limit=5)
        next_word = "<unknown>"
        for candidate_word, _score in candidates:
            if candidate_word in WEAK_TAIL_WORDS:
                continue
            next_word = candidate_word
            break
        if next_word in {"<unknown>", end_token}:
            break
        generated = f"{generated} {next_word}"
        recent_words = generated.split()[-2:]
    cleaned = [word for word in generated.split() if word != start_token]
    return " ".join(cleaned)


def main():
    model, tokenizer, max_sequence_len, start_token, end_token = load_artifacts()

    print("Micro Language Model Demo")
    print("Type a university-related phrase. Press Enter on an empty line to stop.")

    while True:
        seed_text = input("\nInput: ").strip()
        if not seed_text:
            break

        next_word = predict_next_word(
            model,
            tokenizer,
            max_sequence_len,
            seed_text,
            start_token,
            end_token,
        )
        top_words = predict_top_words(
            model,
            tokenizer,
            max_sequence_len,
            seed_text,
            start_token,
            end_token,
            limit=3,
        )
        generated = generate_text(
            model,
            tokenizer,
            max_sequence_len,
            seed_text,
            start_token,
            end_token,
        )
        print(f"Next word: {next_word}")
        print("Top predictions:")
        for rank, (word, score) in enumerate(top_words, start=1):
            print(f"  {rank}. {word} ({score:.2%})")
        print(f"Generated text: {generated}")


if __name__ == "__main__":
    main()
