import torch


def generate_response(
    model,
    tokenizer,
    prompt,
    max_new_tokens=128
):
    messages = [
        {
            "role": "system",
            "content": (
                "You are a helpful customer support assistant."
            )
        },
        {
            "role": "user",
            "content": prompt
        }
    ]

    return generate_chat_response(model, tokenizer, messages, max_new_tokens)


def generate_chat_response(model, tokenizer, messages, max_new_tokens=128):
    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt"
    ).to(model.device)

    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False
        )

    generated_tokens = outputs[
        0, inputs["input_ids"].shape[-1]:
    ]

    return tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True
    ).strip()
