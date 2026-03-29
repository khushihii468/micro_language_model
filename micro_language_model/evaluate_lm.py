from predict import generate_text, load_artifacts, predict_next_word, predict_top_words


PROMPTS = [
    "the examination branch publishes",
    "students fill the examination form",
    "the exam portal displays",
    "the admission portal publishes",
    "students check the admission status",
    "the university releases admission lists",
]


def main():
    model, tokenizer, max_sequence_len, start_token, end_token = load_artifacts()

    print("Language Model Evaluation")
    print()
    for prompt in PROMPTS:
        next_word = predict_next_word(
            model,
            tokenizer,
            max_sequence_len,
            prompt,
            start_token,
            end_token,
        )
        top_words = predict_top_words(
            model,
            tokenizer,
            max_sequence_len,
            prompt,
            start_token,
            end_token,
            limit=3,
        )
        completion = generate_text(
            model,
            tokenizer,
            max_sequence_len,
            prompt,
            start_token,
            end_token,
        )

        print(f"Prompt: {prompt}")
        print(f"Next word: {next_word}")
        print("Top 3:")
        for rank, (word, score) in enumerate(top_words, start=1):
            print(f"  {rank}. {word} ({score:.2%})")
        print(f"Short completion: {completion}")
        print()


if __name__ == "__main__":
    main()
