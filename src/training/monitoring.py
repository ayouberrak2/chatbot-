import json
import torch
import matplotlib.pyplot as plt

from pathlib import Path


def save_training_logs(trainer, output_path):

    path = Path(output_path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(path, "w", encoding="utf-8") as file:

        json.dump(
            trainer.state.log_history,
            file,
            indent=4
        )


def plot_training_loss(trainer):

    logs = trainer.state.log_history

    train_logs = [
        log for log in logs
        if "loss" in log
    ]

    eval_logs = [
        log for log in logs
        if "eval_loss" in log
    ]

    plt.figure(figsize=(12, 6))

    plt.plot(
        [log["step"] for log in train_logs],
        [log["loss"] for log in train_logs],
        label="Training Loss"
    )

    plt.plot(
        [log["step"] for log in eval_logs],
        [log["eval_loss"] for log in eval_logs],
        marker="o",
        label="Validation Loss"
    )

    plt.xlabel("Training Steps")
    plt.ylabel("Loss")
    plt.title("LoRA Fine-Tuning")
    plt.legend()
    plt.grid(True)
    plt.show()


def get_peak_gpu_memory():

    if not torch.cuda.is_available():
        return None

    return round(
        torch.cuda.max_memory_allocated() / 1024**3,
        2
    )


def save_training_metrics(metrics, output_path):

    path = Path(output_path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(path, "w", encoding="utf-8") as file:

        json.dump(
            metrics,
            file,
            indent=4
        )