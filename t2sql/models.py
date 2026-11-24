from __future__ import annotations

import os
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import requests


@dataclass
class Generation:
    text: str
    latency_seconds: float
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    cost_usd: float | None = None


class Model(Protocol):
    def generate(self, prompt: str, max_new_tokens: int = 256) -> Generation: ...

    def generate_messages(
        self, messages: Sequence[dict[str, str]], max_new_tokens: int = 256
    ) -> Generation: ...


class OpenAICompatibleModel:
    def __init__(
        self,
        model: str,
        base_url: str,
        api_key: str = "local",
        provider: str | None = None,
        timeout: float = 120.0,
    ) -> None:
        self.model = model
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.is_openrouter = "openrouter.ai" in base_url
        self.api_key = api_key
        self.provider = provider
        self.timeout = timeout

    def generate(self, prompt: str, max_new_tokens: int = 256) -> Generation:
        return self.generate_messages(
            [{"role": "user", "content": prompt}], max_new_tokens=max_new_tokens
        )

    def generate_messages(
        self, messages: Sequence[dict[str, str]], max_new_tokens: int = 256
    ) -> Generation:
        payload: dict = {
            "model": self.model,
            "messages": list(messages),
            "temperature": 0,
            "max_tokens": max_new_tokens,
        }
        if self.provider:
            payload["provider"] = {"only": [self.provider], "allow_fallbacks": False}
        if self.is_openrouter:
            payload["usage"] = {"include": True}
        started = time.perf_counter()
        response = requests.post(
            self.url,
            headers={"Authorization": f"Bearer {self.api_key}"},
            json=payload,
            timeout=self.timeout,
        )
        response.raise_for_status()
        body = response.json()
        usage = body.get("usage", {})
        return Generation(
            text=body["choices"][0]["message"]["content"],
            latency_seconds=time.perf_counter() - started,
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
            cost_usd=usage.get("cost"),
        )


class HuggingFaceModel:
    def __init__(
        self,
        model_name_or_path: str,
        adapter_path: str | None = None,
        offload_folder: str | None = None,
        revision: str | None = None,
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, revision=revision)
        if torch.cuda.is_available():
            load_options: dict = {"device_map": "auto", "torch_dtype": torch.float16}
            if offload_folder:
                load_options["offload_folder"] = offload_folder
        else:
            # AVX2 CPUs execute float32 matrix operations much faster than
            # emulated float16 operations. Keep the explicit CPU map so PEFT
            # does not recalculate a disk-offload map.
            load_options = {"device_map": {"": "cpu"}, "torch_dtype": torch.float32}
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path, revision=revision, **load_options
        )
        if adapter_path:
            from peft import PeftModel

            adapter_options: dict = {"device_map": load_options["device_map"]}
            if offload_folder:
                adapter_options["offload_folder"] = offload_folder
            self.model = PeftModel.from_pretrained(
                self.model, adapter_path, **adapter_options
            )

    def generate(self, prompt: str, max_new_tokens: int = 256) -> Generation:
        return self.generate_messages(
            [{"role": "user", "content": prompt}], max_new_tokens=max_new_tokens
        )

    def generate_messages(
        self, messages: Sequence[dict[str, str]], max_new_tokens: int = 256
    ) -> Generation:
        text = self.tokenizer.apply_chat_template(
            list(messages), tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(text, return_tensors="pt").to(self.model.device)
        started = time.perf_counter()
        with self.torch.inference_mode():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                max_time=float(os.getenv("T2SQL_MAX_GENERATION_SECONDS", "180")),
                do_sample=False,
            )
        elapsed = time.perf_counter() - started
        generated = outputs[0, inputs["input_ids"].shape[1] :]
        return Generation(
            text=self.tokenizer.decode(generated, skip_special_tokens=True),
            latency_seconds=elapsed,
            prompt_tokens=inputs["input_ids"].shape[1],
            completion_tokens=len(generated),
        )


def local_model_from_env() -> OpenAICompatibleModel:
    return OpenAICompatibleModel(
        model=os.getenv("T2SQL_API_MODEL", "t2sql-q4"),
        base_url=os.getenv("T2SQL_API_BASE", "http://127.0.0.1:8080/v1"),
        api_key=os.getenv("T2SQL_API_KEY", "local"),
        timeout=float(os.getenv("T2SQL_API_TIMEOUT_SECONDS", "600")),
    )
