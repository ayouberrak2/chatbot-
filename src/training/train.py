import torch

from trl import SFTConfig, SFTTrainer


def create_training_config(
    output_dir,
    epochs=10,
    batch_size=4,
    gradient_accumulation=4,
    learning_rate=2e-4,
    max_length=512
):

    use_cuda = torch.cuda.is_available()

    use_bf16 = (
        use_cuda
        and torch.cuda.is_bf16_supported()
    )

    return SFTConfig(
        output_dir=str(output_dir),

        num_train_epochs=epochs,

        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,

        gradient_accumulation_steps=gradient_accumulation,

        learning_rate=learning_rate,
        weight_decay=0.01,

        warmup_ratio=0.03,
        lr_scheduler_type="cosine",

        logging_steps=25,

        eval_strategy="epoch",
        save_strategy="epoch",

        save_total_limit=2,

        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,

        bf16=use_bf16,
        fp16=use_cuda and not use_bf16,

        max_length=max_length,

        completion_only_loss=True,

        gradient_checkpointing=True,

        gradient_checkpointing_kwargs={
            "use_reentrant": False
        },

        report_to="none",

        seed=42
    )


def create_trainer(
    model,
    tokenizer,
    train_dataset,
    validation_dataset,
    config
):

    return SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=train_dataset,
        eval_dataset=validation_dataset,
        args=config
    )


def train_model(trainer):

    return trainer.train()


def save_adapter(
    trainer,
    tokenizer,
    output_path
):

    trainer.save_model(str(output_path))

    tokenizer.save_pretrained(str(output_path))