import re
import unicodedata


def normalize_text(text):
    text = unicodedata.normalize("NFC", text)
    text = re.sub(r"[ \t]+", " ", text)

    return text.strip()


def remove_missing_values(df):
    return df.dropna(
        subset=["instruction", "response"]
    ).copy()


def remove_duplicates(df):
    return df.drop_duplicates(
        subset=["instruction", "response"]
    ).copy()


def normalize_dataset(df):
    df = df.copy()

    for column in ["instruction", "response"]:
        df[column] = df[column].apply(normalize_text)

    return df


def remove_empty_texts(df):
    return df[
        (df["instruction"].str.len() > 0)
        & (df["response"].str.len() > 0)
    ].copy()


def preprocess_dataset(df):
    df = remove_missing_values(df)
    df = normalize_dataset(df)
    df = remove_empty_texts(df)
    df = remove_duplicates(df)

    return df.reset_index(drop=True)