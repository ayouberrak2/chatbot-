from sklearn.model_selection import train_test_split


def split_dataset(df):
    train , split = train_test_split(
        df,
        test_size=0.2,
        stratify=df["intent"],
        random_state=42
    )

    val , test = train_test_split(
        split,
        test_size=0.5,
        stratify=split["intent"],
        random_state=42
    )

    return train , val , test

