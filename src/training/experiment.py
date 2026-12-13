"""Train matched LoRA and QLoRA runs on a single CUDA GPU."""

import argparse
from pathlib import Path
from time import perf_counter

import torch
from datasets import load_from_disk
from transformers import set_seed

from src.model.model_loader import get_compute_dtype, load_base_model
from src.training.lora import apply_lora, create_lora_config
from src.training.monitoring import save_training_logs, save_training_metrics
from src.training.qlora import load_4bit_model, prepare_qlora
from src.training.train import create_trainer, create_training_config, save_adapter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=("lora", "qlora"))
    parser.add_argument("--base", default="outputs/base_model")
    parser.add_argument("--data", type=Path, default=Path("data/processed"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/step4"))
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error(f"CUDA est indisponible avec PyTorch {torch.__version__}.")
    if torch.cuda.device_count() != 1:
        parser.error("Exposez un seul GPU via CUDA_VISIBLE_DEVICES pour les mesures.")

    run = args.output / args.method
    run.mkdir(parents=True)
    train = load_from_disk(str(args.data / "train"))
    validation = load_from_disk(str(args.data / "validation"))
    set_seed(42)
    torch.cuda.reset_peak_memory_stats()
    if args.method == "qlora":
        model, tokenizer = load_4bit_model(args.base)
        model = prepare_qlora(model, create_lora_config(alpha=32))
    else:
        model, tokenizer = load_base_model(args.base)
        model = apply_lora(model, create_lora_config(alpha=32))
    model.config.use_cache = False

    config = create_training_config(run / "checkpoints")
    trainer = create_trainer(model, tokenizer, train, validation, config)
    torch.cuda.synchronize()
    setup_peak = torch.cuda.max_memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    result = trainer.train()
    torch.cuda.synchronize()
    metrics = {
        **result.metrics,
        "wall_time_seconds": perf_counter() - start,
        "setup_peak_allocated_gib": setup_peak / 1024**3,
        "training_peak_allocated_gib": torch.cuda.max_memory_allocated() / 1024**3,
        "training_peak_reserved_gib": torch.cuda.max_memory_reserved() / 1024**3,
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "best_validation_loss": trainer.state.best_metric,
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "gpu": torch.cuda.get_device_name(),
        "compute_dtype": str(get_compute_dtype()),
    }
    save_training_logs(trainer, run / "training_logs.json")
    save_training_metrics(metrics, run / "metrics.json")
    save_adapter(trainer, tokenizer, run / "adapter")


if __name__ == "__main__":
    main()
