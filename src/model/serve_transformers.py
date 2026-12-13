"""Streaming Transformers baseline for the HTTP benchmark."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from threading import Lock

import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from transformers import TextIteratorStreamer

from src.training.lora import load_lora_model


class ChatRequest(BaseModel):
    model: str
    messages: list[dict[str, str]] = Field(min_length=1)
    max_tokens: int = Field(128, ge=1, le=2048)
    temperature: float = 0
    stream: bool = True


def create_app(model, tokenizer, model_name):
    app = FastAPI()
    generation_lock = Lock()

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.post("/v1/chat/completions")
    def chat(request: ChatRequest):
        if request.model != model_name:
            raise HTTPException(404, "Unknown model")
        if not request.stream or request.temperature != 0:
            raise HTTPException(400, "This baseline supports streaming greedy decoding")
        inputs = tokenizer.apply_chat_template(
            request.messages, tokenize=True, add_generation_prompt=True,
            return_dict=True, return_tensors="pt",
        )
        prompt_tokens = inputs["input_ids"].shape[-1]
        if prompt_tokens + request.max_tokens > 2048:
            raise HTTPException(400, "Context limit is 2048 tokens")

        def events():
            streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)

            def generate():
                with generation_lock, torch.inference_mode():
                    return model.generate(
                        **inputs.to(model.device), streamer=streamer,
                        max_new_tokens=request.max_tokens, do_sample=False,
                    )

            with ThreadPoolExecutor(max_workers=1) as worker:
                result = worker.submit(generate)

                def finish_failed_stream(future):
                    if future.exception() is not None:
                        streamer.on_finalized_text("", stream_end=True)

                result.add_done_callback(finish_failed_stream)
                for fragment in streamer:
                    if fragment:
                        payload = {"choices": [{"delta": {"content": fragment}}]}
                        yield f"data: {json.dumps(payload)}\n\n"
                output = result.result()
                count = output.shape[-1] - prompt_tokens
                payload = {"choices": [], "usage": {"completion_tokens": count}}
                yield f"data: {json.dumps(payload)}\n\n"
                yield "data: [DONE]\n\n"

        return StreamingResponse(events(), media_type="text/event-stream")

    return app


def main():
    import uvicorn

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="outputs/base_model")
    parser.add_argument("--adapter", default="outputs/qlora_adapter")
    parser.add_argument("--model", default="support")
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--dtype", choices=("float32", "float16", "bfloat16"))
    args = parser.parse_args()
    dtype = getattr(torch, args.dtype) if args.dtype else None
    model, tokenizer = load_lora_model(args.base, args.adapter, dtype=dtype)
    uvicorn.run(create_app(model, tokenizer, args.model), host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
