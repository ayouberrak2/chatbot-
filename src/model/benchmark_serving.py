"""Measure an OpenAI-compatible streaming server from the client."""

import argparse
import json
import math
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event, Thread
from time import perf_counter

import requests


def stream_chat(url, payload, api_key=None):
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    with requests.post(url, json=payload, headers=headers, stream=True, timeout=(10, 300)) as response:
        response.raise_for_status()
        for line in response.iter_lines(chunk_size=1, decode_unicode=False):
            if line.startswith(b"data:"):
                data = line[5:].strip()
                if data == b"[DONE]":
                    return
                yield json.loads(data)
    raise RuntimeError("Flux interrompu avant la confirmation de fin.")


def measure(url, model, messages, max_tokens, api_key):
    payload = {
        "model": model, "messages": messages, "max_tokens": max_tokens,
        "temperature": 0, "stream": True, "stream_options": {"include_usage": True},
    }
    start = perf_counter()
    first = None
    tokens = None
    for event in stream_chat(url, payload, api_key):
        if first is None and any(choice["delta"].get("content") for choice in event["choices"]):
            first = perf_counter() - start
        if event.get("usage"):
            tokens = event["usage"]["completion_tokens"]
    if tokens is None:
        raise RuntimeError("Le serveur n’a pas renvoyé le nombre de tokens générés.")
    return {"ttft_seconds": first, "latency_seconds": perf_counter() - start, "tokens": tokens}


def percentiles(values):
    values = sorted(value for value in values if value is not None)
    return {
        f"p{percentile}": values[math.ceil(len(values) * percentile / 100) - 1] if values else None
        for percentile in (50, 95)
    }


def benchmark(args, prompts):
    key = os.getenv("CHATBOT_API_KEY")
    url = args.url.rstrip("/") + "/chat/completions"
    for prompt in prompts[:args.warmup]:
        measure(url, args.model, prompt, args.max_tokens, key)

    read_memory = None
    memory_kind = "vram"
    if args.gpu_index is not None:
        import pynvml

        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(args.gpu_index)

        def read_memory():
            return pynvml.nvmlDeviceGetMemoryInfo(handle).used / 1024**2

    if args.pid is not None:
        import psutil

        memory_kind = "ram_rss"
        process = psutil.Process(args.pid)

        def read_memory():
            rss = process.memory_info().rss
            for child in process.children(recursive=True):
                try:
                    rss += child.memory_info().rss
                except psutil.NoSuchProcess:
                    continue
            return rss / 1024**2

    stop = Event()
    idle = read_memory() if read_memory is not None else None
    samples = []

    def sample():
        while not stop.is_set():
            samples.append(read_memory())
            stop.wait(0.05)

    sampler = Thread(target=sample) if read_memory is not None else None
    if sampler:
        sampler.start()
    try:
        start = perf_counter()
        with ThreadPoolExecutor(max_workers=args.concurrency) as workers:
            rows = list(workers.map(
                lambda prompt: measure(url, args.model, prompt, args.max_tokens, key),
                prompts,
            ))
        elapsed = perf_counter() - start
    finally:
        if sampler:
            stop.set()
            sampler.join()
            if args.gpu_index is not None:
                pynvml.nvmlShutdown()

    return {
        "url": url, "model": args.model,
        "requests": len(rows), "concurrency": args.concurrency, "warmup": args.warmup,
        "wall_seconds": elapsed, "max_tokens": args.max_tokens,
        "latency_seconds": percentiles(row["latency_seconds"] for row in rows),
        "ttft_seconds": percentiles(row["ttft_seconds"] for row in rows),
        "responses_with_visible_text": sum(row["ttft_seconds"] is not None for row in rows),
        "requests_per_second": len(rows) / elapsed,
        "output_tokens_per_second": sum(row["tokens"] for row in rows) / elapsed,
        f"idle_{memory_kind}_mib": idle, f"peak_{memory_kind}_mib": max(samples, default=None),
        "gpu_index": args.gpu_index, "pid": args.pid, "measurements": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", default="support")
    parser.add_argument("--test", default="data/processed/test")
    parser.add_argument("--requests", type=int, default=64)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--max-tokens", type=int, default=128)
    memory = parser.add_mutually_exclusive_group()
    memory.add_argument("--gpu-index", type=int)
    memory.add_argument("--pid", type=int, help="Sample aggregate RSS of a local server and its workers.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.requests, args.concurrency, args.max_tokens) < 1 or args.warmup < 0:
        parser.error("Nombre de requêtes, concurrence et tokens invalides.")

    from datasets import load_from_disk

    split = load_from_disk(args.test).shuffle(seed=42)
    if args.requests > len(split) or args.warmup > args.requests:
        parser.error("Le jeu de test ou le nombre de requêtes est trop petit.")
    prompts = split.select(range(args.requests))["prompt"]
    report = benchmark(args, prompts)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "measurements"}, indent=2))


if __name__ == "__main__":
    main()
