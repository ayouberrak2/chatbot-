import torch
from peft import PeftModel, prepare_model_for_kbit_training
from transformers import BitsAndBytesConfig

from src.model.model_loader import get_compute_dtype, load_base_model
from src.training.lora import apply_lora


def load_4bit_model(model_path):
    if not torch.cuda.is_available():
        raise RuntimeError("Cette expérience QLoRA et ses mesures VRAM nécessitent CUDA.")
    config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=get_compute_dtype(),
    )
    return load_base_model(model_path, quantization_config=config)


def prepare_qlora(model, lora_config):
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
    return apply_lora(model, lora_config)


def load_qlora_model(model_path, adapter_path):
    model, tokenizer = load_4bit_model(model_path)
    model = PeftModel.from_pretrained(model, adapter_path)
    model.config.use_cache = True
    model.eval()
    return model, tokenizer
