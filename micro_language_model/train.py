import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "university_text.txt"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "micro_lm.keras"
TOKENIZER_PATH = ARTIFACTS_DIR / "tokenizer.json"
META_PATH = ARTIFACTS_DIR / "metadata.json"
START_TOKEN = "startseq"
END_TOKEN = "endseq"


def load_corpus(path: Path) -> list[str]:
    lines = []
    with path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip().lower()
            if line:
                lines.append(f"{START_TOKEN} {line} {END_TOKEN}")
    return lines


def build_training_data(corpus: list[str]):
    tokenizer = tf.keras.preprocessing.text.Tokenizer(oov_token="<OOV>")
    tokenizer.fit_on_texts(corpus)

    sequences = []
    for line in corpus:
        token_list = tokenizer.texts_to_sequences([line])[0]
        for i in range(2, len(token_list) + 1):
            sequences.append(token_list[:i])

    max_sequence_len = max(len(seq) for seq in sequences)
    padded = pad_sequences(sequences, maxlen=max_sequence_len, padding="pre")
    xs = padded[:, :-1]
    ys = padded[:, -1]

    vocab_size = len(tokenizer.word_index) + 1
    return tokenizer, xs, ys, vocab_size, max_sequence_len


def build_model(vocab_size: int, input_length: int) -> tf.keras.Model:
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(input_length,)),
            tf.keras.layers.Embedding(vocab_size, 48, mask_zero=True),
            tf.keras.layers.GRU(96, return_sequences=True, dropout=0.15),
            tf.keras.layers.GRU(64, dropout=0.15),
            tf.keras.layers.Dense(64, activation="relu"),
            tf.keras.layers.Dropout(0.2),
            tf.keras.layers.Dense(vocab_size, activation="softmax"),
        ]
    )
    model.compile(
        loss="sparse_categorical_crossentropy",
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        metrics=[
            "accuracy",
            tf.keras.metrics.SparseTopKCategoricalAccuracy(k=3, name="top3_accuracy"),
        ],
    )
    return model


def save_artifacts(model, tokenizer, max_sequence_len: int):
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    model.save(MODEL_PATH)
    TOKENIZER_PATH.write_text(tokenizer.to_json(), encoding="utf-8")
    META_PATH.write_text(
        json.dumps(
            {
                "max_sequence_len": max_sequence_len,
                "start_token": START_TOKEN,
                "end_token": END_TOKEN,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def main():
    parser = argparse.ArgumentParser(description="Train a micro language model.")
    parser.add_argument("--epochs", type=int, default=150, help="Training epochs.")
    parser.add_argument("--batch-size", type=int, default=32, help="Training batch size.")
    args = parser.parse_args()

    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    tf.random.set_seed(42)
    np.random.seed(42)

    corpus = load_corpus(DATA_PATH)
    tokenizer, xs, ys, vocab_size, max_sequence_len = build_training_data(corpus)
    model = build_model(vocab_size, max_sequence_len - 1)

    print(f"Loaded {len(corpus)} domain sentences.")
    print(f"Vocabulary size: {vocab_size}")
    print(f"Training samples: {len(xs)}")
    model.summary()

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=20,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=8,
            min_lr=1e-5,
        ),
    ]

    history = model.fit(
        xs,
        ys,
        epochs=args.epochs,
        batch_size=args.batch_size,
        validation_split=0.15,
        callbacks=callbacks,
        verbose=1,
    )
    final_loss = history.history["loss"][-1]
    final_accuracy = history.history["accuracy"][-1]
    final_top3_accuracy = history.history["top3_accuracy"][-1]
    final_val_loss = history.history["val_loss"][-1]
    final_val_accuracy = history.history["val_accuracy"][-1]
    final_val_top3_accuracy = history.history["val_top3_accuracy"][-1]

    save_artifacts(model, tokenizer, max_sequence_len)

    print(f"Saved model to: {MODEL_PATH}")
    print(f"Saved tokenizer to: {TOKENIZER_PATH}")
    print(f"Final loss: {final_loss:.4f}")
    print(f"Final accuracy: {final_accuracy:.4f}")
    print(f"Final top3_accuracy: {final_top3_accuracy:.4f}")
    print(f"Final val_loss: {final_val_loss:.4f}")
    print(f"Final val_accuracy: {final_val_accuracy:.4f}")
    print(f"Final val_top3_accuracy: {final_val_top3_accuracy:.4f}")


if __name__ == "__main__":
    main()
