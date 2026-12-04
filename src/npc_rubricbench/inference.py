"""Backends for local text inference and explicitly configured API generation."""

import os
from concurrent.futures import ThreadPoolExecutor
from functools import cached_property
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from .records import canonical, checksum, read_object


def checkpoint_identity(directory):
    directory = Path(directory)
    if not (directory / "config.json").is_file():
        raise ValueError("model must be a local Hugging Face checkpoint directory with config.json")
    metadata = {
        file.name: checksum(file)
        for file in sorted(directory.iterdir())
        if file.is_file() and file.suffix in {".json", ".jinja", ".model", ".txt"}
    }
    shards = {
        file.name: [file.stat().st_size, file.stat().st_mtime_ns]
        for file in sorted(directory.glob("*.safetensors"))
    }
    if not shards:
        raise ValueError("no model safetensors found")
    return {"directory": str(directory.resolve()), "metadata_sha256": metadata, "shards": shards}


class LocalModel:
    def __init__(self, model, *, tensor_parallel, batch_size, context, token_budget, seed):
        self.model = Path(model)
        self.settings = {
            "tensor_parallel_size": tensor_parallel,
            "max_num_seqs": batch_size,
            "max_model_len": context,
            "max_num_batched_tokens": token_budget,
        }
        self.seed = seed

    @cached_property
    def engine(self):
        from vllm import LLM

        return LLM(
            model=str(self.model),
            **self.settings,
            dtype="bfloat16",
            enforce_eager=True,
            gpu_memory_utilization=0.85,
            async_scheduling=False,
            disable_custom_all_reduce=True,
            limit_mm_per_prompt={"image": 0, "video": 0},
            enable_chunked_prefill=True,
        )

    @cached_property
    def tokenizer(self):
        from tokenizers import Tokenizer

        return Tokenizer.from_file(str(self.model / "tokenizer.json"))

    def sampling(self, limit):
        from vllm import SamplingParams

        return SamplingParams(
            max_tokens=limit, temperature=0, top_p=1, seed=self.seed, skip_special_tokens=True
        )

    @staticmethod
    def completion(result, cap):
        (output,) = result.outputs
        return {
            "raw_text": output.text,
            "finish_reason": output.finish_reason,
            "stop_reason": output.stop_reason,
            "generated_token_ids": list(output.token_ids),
            "generated_tokens": len(output.token_ids),
            "max_tokens": cap,
        }

    def chat(self, prompts, limit):
        conversations = [[{"role": "user", "content": text}] for text in prompts]
        results = self.engine.chat(conversations, self.sampling(limit), use_tqdm=False)
        return [self.completion(result, limit) for result in results]

    def native(self, prompts, limit):
        requests = [{"prompt_token_ids": token_ids} for token_ids in prompts]
        results = self.engine.generate(requests, self.sampling(limit), use_tqdm=False)
        completions = []
        for result, expected_ids in zip(results, prompts, strict=True):
            if list(result.prompt_token_ids) != expected_ids:
                raise ValueError("engine returned a different native prompt")
            completions.append(self.completion(result, limit))
        return completions


class APIModel:
    def __init__(self, model, base_url, concurrency, token_parameter):
        base = urlsplit(base_url)
        if (
            base.scheme not in {"http", "https"}
            or not base.hostname
            or base.username
            or base.password
            or base.query
            or base.fragment
        ):
            raise ValueError("API base must be an HTTP(S) URL without credentials or query parameters")
        if base.scheme != "https" and base.hostname not in {"localhost", "127.0.0.1", "::1"}:
            raise ValueError("a nonlocal API endpoint must use HTTPS")
        self.model = model
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.concurrency = concurrency
        self.token_parameter = token_parameter
        self.key = os.environ.get("NPC_API_KEY")

    def _chat(self, text, limit):
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": text}],
            self.token_parameter: limit,
        }
        headers = {"Content-Type": "application/json"}
        if self.key:
            headers["Authorization"] = f"Bearer {self.key}"
        request = Request(self.url, data=canonical(payload).encode(), headers=headers, method="POST")
        try:
            with urlopen(request, timeout=300) as result:
                body = read_object(result.read())
        except HTTPError as error:
            raise ValueError(f"API candidate generation returned HTTP {error.code}") from None
        (choice,) = body["choices"]
        content = choice["message"].get("content")
        if content is not None and not isinstance(content, str):
            raise ValueError("the API must return a text chat completion")
        return {
            "raw_text": content or "",
            "finish_reason": choice["finish_reason"],
            "raw_provider": body,
            "max_tokens": limit,
        }

    def chat(self, prompts, limit):
        with ThreadPoolExecutor(max_workers=self.concurrency) as pool:
            return list(pool.map(lambda text: self._chat(text, limit), prompts))
