import torch

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer
)


def get_compute_dtype():
    if torch.cuda.is_available():
        if torch.cuda.is_bf16_supported():
            return torch.bfloat16

        return torch.float16

    return torch.float32


def load_base_model(model_id, *, quantization_config=None, dtype=None):

    device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        local_files_only=True
    )

    model_options = {}
    if quantization_config is not None:
        model_options["quantization_config"] = quantization_config

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=dtype if dtype is not None else get_compute_dtype(),
        device_map={"": device},
        local_files_only=True,
        **model_options
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model.eval()

    return model, tokenizer

def get_model_parameters(model):
    total = sum(
        p.numel() for p in model.parameters()
    )

    trainable = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    return {
        "total_parameters": total,
        "trainable_parameters": trainable,
        "trainable_percentage": 100 * trainable / total
    }
