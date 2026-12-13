"""Evaluate available chatbot models and export a blinded review sheet."""

import argparse
import csv
import gc
import json
import random
from pathlib import Path
from statistics import mean

import torch
from datasets import load_from_disk

from src.model.baseline import generate_chat_response
from src.model.model_loader import load_base_model
from src.training.lora import load_lora_model
from src.training.qlora import load_qlora_model


def score(rows, bert_model):
    from rouge_score.rouge_scorer import RougeScorer
    from sacrebleu.metrics import BLEU

    predictions = [row["response"] for row in rows]
    references = [row["reference"] for row in rows]
    bleu = BLEU()
    rouge = RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    rouge_rows = [rouge.score(ref, pred) for ref, pred in zip(references, predictions)]
    metrics = {
        "samples": len(rows),
        "bleu": bleu.corpus_score(predictions, [references]).score,
        "bleu_signature": str(bleu.get_signature()),
        **{name: mean(row[name].fmeasure for row in rouge_rows) for name in rouge.rouge_types},
    }
    if bert_model is not None:
        from bert_score import score as bert_score

        (precision, recall, f1), signature = bert_score(
            predictions, references, lang="en", model_type=bert_model,
            return_hash=True, batch_size=8,
        )
        metrics.update(
            bertscore_precision=precision.mean().item(),
            bertscore_recall=recall.mean().item(),
            bertscore_f1=f1.mean().item(),
            bertscore_signature=signature,
        )
    return metrics


def export_review(rows, output, size):
    rng = random.Random(42)
    ids = sorted({row["test_id"] for row in rows})
    selected = set(rng.sample(ids, min(size, len(ids))))
    review = [row for row in rows if row["test_id"] in selected]
    rng.shuffle(review)
    rubric = ["pertinence", "exactitude", "coherence", "qualite", "hallucination",
              "affirmation_et_source", "commentaire"]
    fields = ["review_id", "test_id", "prompt", "reference", "response"]
    key = {}
    with (output / "evaluation_humaine.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fields + rubric)
        writer.writeheader()
        for review_id, row in enumerate(review, 1):
            key[review_id] = row["model"]
            writer.writerow({
                "review_id": review_id,
                **{name: row[name] for name in fields[1:]},
            })
    (output / "cle_evaluation.json").write_text(json.dumps(key, indent=2), encoding="utf-8")


def score_exports(output, models, bert_model):
    scores = {}
    for name in models:
        path = output / f"{name}_responses.jsonl"
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        scores[name] = score(rows, bert_model)
    (output / "scores.json").write_text(json.dumps(scores, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="outputs/base_model")
    parser.add_argument("--lora", default="outputs/lora_model")
    parser.add_argument("--qlora", default="artifacts/step4/qlora/adapter")
    parser.add_argument("--qlora-dense", action="store_true",
                        help="Evaluate the QLoRA adapter on the unquantized base.")
    parser.add_argument("--test", default="data/processed/test")
    parser.add_argument("--output", type=Path, default=Path("artifacts/step4/evaluation"))
    parser.add_argument("--models", nargs="+", choices=("base", "lora", "qlora"),
                        default=("base", "lora", "qlora"))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--review-size", type=int, default=30)
    parser.add_argument("--bert-model", default="distilbert-base-uncased")
    parser.add_argument("--skip-bertscore", action="store_true")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--responses-only", action="store_true")
    modes.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    if any(value is not None and value < 1 for value in
           (args.limit, args.max_new_tokens, args.review_size)):
        parser.error("Les tailles doivent être strictement positives.")
    models = tuple(dict.fromkeys(args.models))
    bert_model = None if args.skip_bertscore else args.bert_model
    if args.score_only:
        score_exports(args.output, models, bert_model)
        return

    qlora_loader = load_lora_model if args.qlora_dense else load_qlora_model
    loaders = {
        "base": (load_base_model, (args.base,)),
        "lora": (load_lora_model, (args.base, args.lora)),
        "qlora": (qlora_loader, (args.base, args.qlora)),
    }
    for name in models:
        for path in loaders[name][1]:
            if not Path(path).is_dir():
                parser.error(f"Modèle {name} introuvable dans {path}.")
    if "qlora" in models and not args.qlora_dense and not torch.cuda.is_available():
        parser.error("CUDA est indisponible pour charger le modèle QLoRA.")

    split = load_from_disk(args.test)
    ids = list(range(len(split)))
    random.Random(42).shuffle(ids)
    ids = ids[:args.limit]
    if not ids:
        parser.error("Le jeu de test est vide.")
    args.output.mkdir(parents=True)
    all_rows = []
    for name in models:
        load, paths = loaders[name]
        model, tokenizer = load(*paths)
        with (args.output / f"{name}_responses.jsonl").open(
            "w", encoding="utf-8", buffering=1,
        ) as file:
            for test_id in ids:
                example = split[test_id]
                row = {
                    "model": name,
                    "base_precision": "nf4" if name == "qlora" and not args.qlora_dense
                    else str(model.dtype),
                    "test_id": test_id,
                    "prompt": "\n".join(f"{msg['role']}: {msg['content']}" for msg in example["prompt"]),
                    "reference": "\n".join(msg["content"] for msg in example["completion"]),
                    "response": generate_chat_response(
                        model, tokenizer, example["prompt"], args.max_new_tokens,
                    ),
                }
                all_rows.append(row)
                file.write(json.dumps(row, ensure_ascii=False) + "\n")
        del model, tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    export_review(all_rows, args.output, args.review_size)
    if not args.responses_only:
        score_exports(args.output, models, bert_model)


if __name__ == "__main__":
    main()
