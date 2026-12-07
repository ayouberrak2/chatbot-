from datasets import load_dataset


def load_fucking_dataset():
    dataset = load_dataset(
        "bitext/Bitext-customer-support-llm-chatbot-training-dataset"
    )

    return dataset["train"].to_pandas()
