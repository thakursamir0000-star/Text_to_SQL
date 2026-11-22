import argparse
import threading
import time
import uuid
from pathlib import Path

from t2sql.models import HuggingFaceModel


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Serve the Qwen base plus LoRA adapter through a local OpenAI-compatible API"
    )
    parser.add_argument("--model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument(
        "--offload-folder",
        help="Directory for model weights that do not fit in RAM (prefer a drive with ample space)",
    )
    args = parser.parse_args()

    import uvicorn
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel, Field

    class Message(BaseModel):
        role: str
        content: str

    class ChatRequest(BaseModel):
        model: str = "t2sql-lora"
        messages: list[Message]
        max_tokens: int = Field(default=256, ge=1, le=512)
        temperature: float = 0.0

    app = FastAPI(title="Local Text-to-SQL LoRA server")
    if args.offload_folder:
        Path(args.offload_folder).mkdir(parents=True, exist_ok=True)
    model = HuggingFaceModel(args.model, args.adapter, offload_folder=args.offload_folder)
    generation_lock = threading.Lock()

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "model": args.model, "adapter": args.adapter}

    @app.post("/v1/chat/completions")
    def chat(request: ChatRequest) -> dict:
        user_messages = [message.content for message in request.messages if message.role == "user"]
        if not user_messages:
            raise HTTPException(status_code=400, detail="At least one user message is required")
        if not generation_lock.acquire(blocking=False):
            raise HTTPException(
                status_code=429,
                detail="The local model is already generating a query. Wait for it to finish.",
            )
        try:
            generation = model.generate(user_messages[-1], request.max_tokens)
        finally:
            generation_lock.release()
        created = int(time.time())
        return {
            "id": f"chatcmpl-{uuid.uuid4().hex}",
            "object": "chat.completion",
            "created": created,
            "model": request.model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": generation.text},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": generation.prompt_tokens,
                "completion_tokens": generation.completion_tokens,
                "total_tokens": (generation.prompt_tokens or 0)
                + (generation.completion_tokens or 0),
            },
        }

    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
