from flask import Flask, render_template_string, request

from predict import generate_text, load_artifacts, predict_next_word, predict_top_words
from predict_classifier import classify_query, load_classifier_artifacts


app = Flask(__name__)

BASE_PAGE = """
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Micro Language Model Demo</title>
  <style>
    :root {
      --bg: #f5efe6;
      --panel: #fffaf2;
      --ink: #1f2933;
      --accent: #9f2b00;
      --accent-soft: #f3d3c7;
      --border: #d9c3b5;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: Georgia, "Times New Roman", serif;
      background:
        radial-gradient(circle at top left, #fff7df 0, transparent 35%),
        linear-gradient(135deg, #f4efe8 0%, #efe3d6 100%);
      color: var(--ink);
      min-height: 100vh;
      display: grid;
      place-items: center;
      padding: 24px;
    }
    .card {
      width: min(760px, 100%);
      background: rgba(255, 250, 242, 0.94);
      border: 1px solid var(--border);
      border-radius: 20px;
      box-shadow: 0 20px 50px rgba(70, 46, 24, 0.12);
      overflow: hidden;
    }
    .hero {
      padding: 28px 28px 12px;
      background: linear-gradient(135deg, rgba(159, 43, 0, 0.08), rgba(255, 255, 255, 0));
    }
    h1 {
      margin: 0 0 8px;
      font-size: clamp(2rem, 5vw, 3rem);
      line-height: 1;
    }
    p {
      margin: 0;
      line-height: 1.5;
    }
    form {
      padding: 20px 28px 28px;
      display: grid;
      gap: 16px;
    }
    label {
      font-size: 0.95rem;
      font-weight: 700;
      letter-spacing: 0.04em;
      text-transform: uppercase;
      color: #5d463a;
    }
    textarea {
      width: 100%;
      min-height: 120px;
      border-radius: 14px;
      border: 1px solid var(--border);
      padding: 16px;
      font: inherit;
      resize: vertical;
      background: #fffdf9;
      color: var(--ink);
    }
    button {
      width: fit-content;
      border: 0;
      border-radius: 999px;
      padding: 12px 18px;
      font: inherit;
      font-weight: 700;
      background: var(--accent);
      color: white;
      cursor: pointer;
    }
    .results {
      display: grid;
      gap: 12px;
    }
    .top-list {
      margin: 0;
      padding-left: 20px;
    }
    .top-list li {
      margin: 6px 0;
    }
    .result-box {
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 16px;
    }
    .result-box strong {
      display: block;
      margin-bottom: 8px;
      color: var(--accent);
    }
    .hint {
      color: #6b7280;
      font-size: 0.95rem;
    }
    .nav {
      display: flex;
      gap: 12px;
      flex-wrap: wrap;
      padding: 0 28px 12px;
    }
    .nav a {
      text-decoration: none;
      color: var(--accent);
      font-weight: 700;
    }
    .error {
      color: #8a1c0f;
      background: var(--accent-soft);
      border-radius: 12px;
      padding: 12px 14px;
    }
  </style>
</head>
<body>
  <main class="card">
    <section class="hero">
      <p class="hint">TensorFlow mini project demo</p>
      <h1>University Micro Language Model</h1>
      <p>{{ subtitle }}</p>
    </section>
    <nav class="nav">
      <a href="/">Language Model</a>
      <a href="/classifier">Query Classifier</a>
    </nav>
    <form method="post">
      <div>
        <label for="seed_text">{{ input_label }}</label>
        <textarea id="seed_text" name="seed_text" placeholder="{{ placeholder }}">{{ seed_text }}</textarea>
      </div>
      <button type="submit">{{ button_text }}</button>
      <p class="hint">{{ hint_text }}</p>
      {% if error %}
      <div class="error">{{ error }}</div>
      {% endif %}
      {% if next_word %}
      <section class="results">
        <div class="result-box">
          <strong>Next Word</strong>
          <div>{{ next_word }}</div>
        </div>
        {% if top_words %}
        <div class="result-box">
          <strong>Top 3 Predictions</strong>
          <ol class="top-list">
            {% for word, score in top_words %}
            <li>{{ word }} ({{ score }})</li>
            {% endfor %}
          </ol>
        </div>
        {% endif %}
        <div class="result-box">
          <strong>Short Completion</strong>
          <div>{{ generated_text }}</div>
        </div>
      </section>
      {% endif %}
      {% if classification %}
      <section class="results">
        <div class="result-box">
          <strong>Predicted Category</strong>
          <div>{{ classification }}</div>
        </div>
        <div class="result-box">
          <strong>Confidence</strong>
          <div>{{ confidence }}</div>
        </div>
      </section>
      {% endif %}
    </form>
  </main>
</body>
</html>
"""


try:
    MODEL, TOKENIZER, MAX_SEQUENCE_LEN, START_TOKEN, END_TOKEN = load_artifacts()
    LOAD_ERROR = None
except FileNotFoundError:
    MODEL = TOKENIZER = MAX_SEQUENCE_LEN = START_TOKEN = END_TOKEN = None
    LOAD_ERROR = "Model artifacts are missing. Run train.py before starting the web app."

try:
    CLASSIFIER_MODEL, CLASSIFIER_TOKENIZER, CLASSIFIER_MAX_LEN, CLASSIFIER_LABELS = load_classifier_artifacts()
    CLASSIFIER_ERROR = None
except FileNotFoundError:
    CLASSIFIER_MODEL = CLASSIFIER_TOKENIZER = CLASSIFIER_MAX_LEN = CLASSIFIER_LABELS = None
    CLASSIFIER_ERROR = "Classifier artifacts are missing. Run train_classifier.py before using the classifier page."


@app.route("/", methods=["GET", "POST"])
def index():
    seed_text = ""
    next_word = None
    top_words = []
    generated_text = None
    error = LOAD_ERROR

    if request.method == "POST":
        seed_text = request.form.get("seed_text", "").strip()
        if not seed_text:
            error = "Enter a university-related phrase."
        elif LOAD_ERROR:
            error = LOAD_ERROR
        else:
            next_word = predict_next_word(
                MODEL,
                TOKENIZER,
                MAX_SEQUENCE_LEN,
                seed_text,
                START_TOKEN,
                END_TOKEN,
            )
            top_words = [
                (word, f"{score:.2%}")
                for word, score in predict_top_words(
                    MODEL,
                    TOKENIZER,
                    MAX_SEQUENCE_LEN,
                    seed_text,
                    START_TOKEN,
                    END_TOKEN,
                    limit=3,
                )
            ]
            generated_text = generate_text(
                MODEL,
                TOKENIZER,
                MAX_SEQUENCE_LEN,
                seed_text,
                START_TOKEN,
                END_TOKEN,
            )

    return render_template_string(
        BASE_PAGE,
        seed_text=seed_text,
        next_word=next_word,
        top_words=top_words,
        generated_text=generated_text,
        error=error,
        classification=None,
        confidence=None,
        subtitle="Enter a Delhi University admissions or examination phrase and the model predicts the next word, shows the top options, and gives a short completion.",
        input_label="Admissions Or Exam Text",
        placeholder="Example: the examination branch publishes",
        button_text="Generate",
        hint_text='Try: "the examination branch publishes", "students fill the examination form", "the admission portal displays"',
    )


@app.route("/classifier", methods=["GET", "POST"])
def classifier():
    seed_text = ""
    classification = None
    confidence = None
    error = CLASSIFIER_ERROR

    if request.method == "POST":
        seed_text = request.form.get("seed_text", "").strip()
        if not seed_text:
            error = "Enter a Delhi University-related query."
        elif CLASSIFIER_ERROR:
            error = CLASSIFIER_ERROR
        else:
            label, score = classify_query(
                CLASSIFIER_MODEL,
                CLASSIFIER_TOKENIZER,
                CLASSIFIER_MAX_LEN,
                CLASSIFIER_LABELS,
                seed_text,
            )
            classification = label
            confidence = f"{score:.2%}"

    return render_template_string(
        BASE_PAGE,
        seed_text=seed_text,
        next_word=None,
        top_words=[],
        generated_text=None,
        classification=classification,
        confidence=confidence,
        subtitle="Enter a Delhi University query and the model classifies which business area it belongs to.",
        input_label="Student Query",
        placeholder="Example: how do i apply for revaluation",
        button_text="Classify",
        hint_text='Try: "how do i apply for revaluation", "where can i get a transcript", "what is the last date for admission"',
        error=error,
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
