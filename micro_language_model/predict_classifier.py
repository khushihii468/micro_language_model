import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import tokenizer_from_json


BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "du_query_classifier.keras"
TOKENIZER_PATH = ARTIFACTS_DIR / "du_query_tokenizer.json"
META_PATH = ARTIFACTS_DIR / "du_query_classifier_meta.json"


def load_classifier_artifacts():
    if not MODEL_PATH.exists() or not TOKENIZER_PATH.exists() or not META_PATH.exists():
        raise FileNotFoundError(
            "Classifier artifacts are missing. Run train_classifier.py first."
        )

    model = tf.keras.models.load_model(MODEL_PATH)
    tokenizer = tokenizer_from_json(TOKENIZER_PATH.read_text(encoding="utf-8"))
    metadata = json.loads(META_PATH.read_text(encoding="utf-8"))
    return model, tokenizer, metadata["max_len"], metadata["labels"]


def classify_query(model, tokenizer, max_len: int, labels, text: str):
    sequence = tokenizer.texts_to_sequences([text.lower().strip()])
    padded = pad_sequences(sequence, maxlen=max_len, padding="post")
    probabilities = model.predict(padded, verbose=0)[0]
    index = int(np.argmax(probabilities))
    return labels[index], float(probabilities[index])


def main():
    model, tokenizer, max_len, labels = load_classifier_artifacts()
    print("Delhi University Query Classifier")
    print("Type a query. Press Enter on an empty line to stop.")

    while True:
        text = input("\nQuery: ").strip()
        if not text:
            break
        label, confidence = classify_query(model, tokenizer, max_len, labels, text)
        print(f"Predicted category: {label}")
        print(f"Confidence: {confidence:.2%}")


if __name__ == "__main__":
    main()
