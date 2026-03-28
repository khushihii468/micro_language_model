import csv
import json
import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "du_query_classifier.csv"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "du_query_classifier.keras"
TOKENIZER_PATH = ARTIFACTS_DIR / "du_query_tokenizer.json"
META_PATH = ARTIFACTS_DIR / "du_query_classifier_meta.json"


def load_rows(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        return [(row["query"].strip().lower(), row["label"].strip()) for row in reader]


def prepare_data(rows):
    texts = [query for query, _ in rows]
    labels = [label for _, label in rows]
    label_names = sorted(set(labels))
    label_to_index = {label: idx for idx, label in enumerate(label_names)}
    y = np.array([label_to_index[label] for label in labels], dtype=np.int32)

    tokenizer = tf.keras.preprocessing.text.Tokenizer(oov_token="<OOV>")
    tokenizer.fit_on_texts(texts)
    sequences = tokenizer.texts_to_sequences(texts)
    max_len = max(len(seq) for seq in sequences)
    x = pad_sequences(sequences, maxlen=max_len, padding="post")
    vocab_size = len(tokenizer.word_index) + 1
    return tokenizer, x, y, vocab_size, max_len, label_names


def stratified_split(x, y, val_per_class: int = 2, seed: int = 42):
    rng = np.random.default_rng(seed)
    train_indices = []
    val_indices = []
    for label in sorted(set(y.tolist())):
        indices = np.where(y == label)[0]
        indices = rng.permutation(indices)
        val_count = min(val_per_class, max(1, len(indices) // 5))
        val_indices.extend(indices[:val_count].tolist())
        train_indices.extend(indices[val_count:].tolist())
    return x[train_indices], x[val_indices], y[train_indices], y[val_indices]


def build_model(vocab_size: int, max_len: int, num_classes: int):
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(max_len,)),
            tf.keras.layers.Embedding(vocab_size, 24, mask_zero=True),
            tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(24, dropout=0.2)),
            tf.keras.layers.Dense(32, activation="relu"),
            tf.keras.layers.Dropout(0.2),
            tf.keras.layers.Dense(num_classes, activation="softmax"),
        ]
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def save_artifacts(model, tokenizer, max_len: int, label_names):
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    model.save(MODEL_PATH)
    TOKENIZER_PATH.write_text(tokenizer.to_json(), encoding="utf-8")
    META_PATH.write_text(
        json.dumps({"max_len": max_len, "labels": label_names}, indent=2),
        encoding="utf-8",
    )


def main():
    parser = argparse.ArgumentParser(description="Train the Delhi University query classifier.")
    parser.add_argument("--epochs", type=int, default=120, help="Training epochs.")
    parser.add_argument("--batch-size", type=int, default=8, help="Training batch size.")
    args = parser.parse_args()

    tf.random.set_seed(42)
    np.random.seed(42)

    rows = load_rows(DATA_PATH)
    tokenizer, x, y, vocab_size, max_len, label_names = prepare_data(rows)
    x_train, x_val, y_train, y_val = stratified_split(x, y)
    model = build_model(vocab_size, max_len, len(label_names))

    print(f"Loaded {len(rows)} labeled queries.")
    print(f"Classes: {label_names}")
    print(f"Vocabulary size: {vocab_size}")
    print(f"Train samples: {len(x_train)}")
    print(f"Validation samples: {len(x_val)}")
    model.summary()

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=15,
            restore_best_weights=True,
        )
    ]

    history = model.fit(
        x_train,
        y_train,
        epochs=args.epochs,
        batch_size=args.batch_size,
        validation_data=(x_val, y_val),
        callbacks=callbacks,
        verbose=1,
    )

    save_artifacts(model, tokenizer, max_len, label_names)
    print(f"Saved classifier model to: {MODEL_PATH}")
    print(f"Final loss: {history.history['loss'][-1]:.4f}")
    print(f"Final accuracy: {history.history['accuracy'][-1]:.4f}")
    print(f"Final val_loss: {history.history['val_loss'][-1]:.4f}")
    print(f"Final val_accuracy: {history.history['val_accuracy'][-1]:.4f}")


if __name__ == "__main__":
    main()
