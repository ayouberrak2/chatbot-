from datasets import Dataset


SYSTEME_PROMT = (
    "You are a helpful customer support assistant."
)

def create_conversation(data):
    return {
        "messages":[
            {
                "role":"system",
                "content":SYSTEME_PROMT
            },
            {
                "role":"user",
                "content":data["instruction"]
            },
            {
                "role":"assistant",
                "content":data["response"]
            }
        ]
    }


def create_full_prompt(data):
    prompt = create_conversation(data)

    return {
        "prompt": prompt["messages"][:2],
        "completion": prompt["messages"][2:]
    }


def prepare_dataset(df):
    dataset = Dataset.from_pandas(
        df,
        preserve_index=False
    )
    return dataset.map(
        create_full_prompt,
        remove_columns=dataset.column_names
    )


