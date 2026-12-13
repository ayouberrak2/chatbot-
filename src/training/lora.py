from peft import (
    LoraConfig,
    get_peft_model,
    TaskType,
    PeftModel
)

from src.model.model_loader import load_base_model


def create_lora_config(rank=16,alpha=31,dropout=0.05):
    return LoraConfig(
        r=rank,
        lora_alpha=alpha,
        lora_dropout=dropout,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj"
        ],

        bias = "none",
        task_type = TaskType.CAUSAL_LM
    )


def apply_lora(model,config):
    model = get_peft_model(model, config)
    model.print_trainable_parameters()

    return model


def load_lora_model(base_model_path, adapter_path, *, dtype=None):

    model, tokenizer = load_base_model(
        base_model_path, dtype=dtype
    )

    model = PeftModel.from_pretrained(
        model,
        adapter_path
    )

    model.config.use_cache = True

    model.eval()
    return model , tokenizer


