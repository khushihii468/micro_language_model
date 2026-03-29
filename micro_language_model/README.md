# Micro Language Model for Universities with Affiliated Colleges

This mini project builds a small TensorFlow language model trained on university and affiliated-college domain text.

## What it does

- learns domain vocabulary from university-related sentences
- predicts the next word for a given input phrase
- shows the top 3 next-word candidates for a clearer demo
- generates a short follow-up completion instead of a long unstable sentence
- includes a simple browser UI for project demonstration
- includes a second TensorFlow model that classifies Delhi University queries into business categories

## Project structure

```text
micro_language_model/
├── data/university_text.txt
├── train.py
├── train_classifier.py
├── predict.py
├── predict_classifier.py
├── evaluate_lm.py
├── app.py
├── requirements.txt
└── artifacts/  # created after training
```

## Setup

```bash
cd /Users/khushinayak/Documents/Playground/micro_language_model
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Train

```bash
python3 train.py --epochs 150
```

The training script prints `model.summary()` so you can show the parameter count in your project demo.

## Predict

```bash
python3 predict.py
```

## Evaluate Language Model

```bash
python3 evaluate_lm.py
```

## Train Query Classifier

```bash
python3 train_classifier.py --epochs 120 --batch-size 8
```

## Predict Query Category

```bash
python3 predict_classifier.py
```

## Web Demo

```bash
python3 app.py
```

Then open:

- [http://127.0.0.1:5000](http://127.0.0.1:5000)

Pages:

- `/` for the micro language model
- `/classifier` for the Delhi University query classifier

Try inputs like:

- `the examination branch publishes`
- `students fill the examination form`
- `the exam portal displays`
- `the admission portal publishes`

## Notes

- The dataset is intentionally small for a mini project.
- The dataset includes cleaned content grounded in the provided RTF and public University of Delhi pages.
- The language model is now focused on Delhi University admissions and examination text for better next-word behavior.
- The UI now shows top-3 next-word predictions and a short completion to make the language-model demo easier to evaluate.
- The classifier uses a small labeled Delhi University query dataset for categories like admission, examination, certificate, affiliation, fee, scholarship, grievance, and result.
- You can improve results by adding more domain sentences to `data/university_text.txt`.
- This is a micro domain language model, not a full large language model.
