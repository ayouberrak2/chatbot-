from transformers import AutoTokenizer

def load_tokenizer(model_id):
    return AutoTokenizer.from_pretrained(model_id)


def tokenize_by_words(text):
    return text.split()

def tokenize_by_characters(text):
    return list(text)


def tokenize_by_subwords(text, tokenizer):
    return tokenizer.tokenize(text)


def encode_text(text, tokenizer):
    return tokenizer.encode(text)


def decode_tokens(tokens, tokenizer):
    return tokenizer.decode(tokens)


def apply_chat_template(messages, tokenizer):
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False
    )


def count_tokens(text, tokenizer):
    return len(tokenizer.encode(
        text,
        add_special_tokens=False
    ))


def count_conversation_tokens(example, tokenizer):
    messages = example["prompt"] + example["completion"]

    tokens = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=False
    )

    return len(tokens)
