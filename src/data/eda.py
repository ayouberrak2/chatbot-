import matplotlib.pyplot as plt


def get_dataset_info(df):
    return {
        "rows": df.shape[0],
        "columns": df.shape[1],
        "duplicates": df.duplicated().sum(),
        "categories": df["category"].nunique(),
        "intents": df["intent"].nunique()
    }


def get_missing_values(df):
    return df.isnull().sum()

def get_category_distribution(df):
    return df["category"].value_counts()

def get_intent_distribution(df):
    return df["intent"].value_counts()

def plot_distribution(df,column):
    fig,ax = plt.subplots(figsize=(12,5))
    df[column].value_counts().plot(
        kind="bar",
        ax=ax
    )

    ax.set_title(f"Distribution of {column}")

    plt.tight_layout()



def analyze_text_len(df,column):
    return df[column].str.split().str.len().describe()