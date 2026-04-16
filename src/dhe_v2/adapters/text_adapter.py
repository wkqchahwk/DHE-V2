from __future__ import annotations

from array import array
import hashlib
import os
import re
from typing import Protocol

from ..core.config import DHEConfig

try:
    import torch
    from transformers import AutoModel, AutoTokenizer
except ImportError:  # pragma: no cover - optional dependency
    torch = None
    AutoModel = None
    AutoTokenizer = None


TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")


def _load_env_value(name: str, dotenv_path: str = ".env") -> str | None:
    value = os.environ.get(name)
    if value:
        return value
    if not os.path.exists(dotenv_path):
        return None

    try:
        with open(dotenv_path, "r", encoding="utf-8") as handle:
            for line in handle:
                stripped = line.strip()
                if not stripped or stripped.startswith("#") or "=" not in stripped:
                    continue
                key, raw_value = stripped.split("=", 1)
                if key.strip() != name:
                    continue
                return raw_value.strip().strip('"').strip("'")
    except OSError:
        return None
    return None


class TextEmbeddingAdapter(Protocol):
    backend_name: str
    output_dim: int

    def encode(self, text: str) -> array: ...

    def tokenize(self, text: str) -> list[str]: ...


class HashedTextVectorizer:
    backend_name = "hashed"

    def __init__(self, input_dim: int):
        self.input_dim = input_dim
        self.output_dim = input_dim

    def encode(self, text: str) -> array:
        vector = array("f", [0.0]) * self.input_dim
        tokens = self.tokenize(text)
        if not tokens:
            return vector

        for token in tokens:
            index = self._stable_index(token)
            vector[index] += 1.0

        for first, second in zip(tokens, tokens[1:]):
            index = self._stable_index(f"{first}|{second}")
            vector[index] += 0.5

        return vector

    def tokenize(self, text: str) -> list[str]:
        return [match.group(0).lower() for match in TOKEN_RE.finditer(text)]

    def _stable_index(self, token: str) -> int:
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
        return int.from_bytes(digest, "little") % self.input_dim


class Llama32TextEmbedder:
    backend_name = "llama32"

    def __init__(
        self,
        model_id: str,
        local_model_path: str = "",
        max_length: int = 512,
        device: str = "auto",
    ) -> None:
        if torch is None or AutoModel is None or AutoTokenizer is None:
            raise RuntimeError(
                "LLaMA 3.2 text embedding requires optional dependencies 'torch' and 'transformers'."
            )

        self.model_id = model_id
        self.local_model_path = local_model_path.strip()
        self.max_length = max_length
        self.device = self._resolve_device(device)
        model_source = self.local_model_path or model_id
        token = self._resolve_token()
        self.tokenizer = AutoTokenizer.from_pretrained(model_source, token=token)
        if self.tokenizer.pad_token is None and self.tokenizer.eos_token is not None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModel.from_pretrained(model_source, token=token)
        self.model.eval()
        self.model.to(self.device)
        self.output_dim = int(self.model.config.hidden_size)

    def encode(self, text: str) -> array:
        if not text.strip():
            return array("f", [0.0]) * self.output_dim

        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_length,
            padding=True,
        )
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        with torch.inference_mode():
            outputs = self.model(**inputs)
        hidden = outputs.last_hidden_state[0]
        mask = inputs["attention_mask"][0].unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(dim=0) / mask.sum().clamp_min(1.0)
        return array("f", pooled.detach().cpu().to(torch.float32).tolist())

    def tokenize(self, text: str) -> list[str]:
        return [match.group(0).lower() for match in TOKEN_RE.finditer(text)]

    def _resolve_device(self, requested: str) -> str:
        if requested != "auto":
            return requested
        if torch.cuda.is_available():
            return "cuda"
        return "cpu"

    def _resolve_token(self) -> str | None:
        return _load_env_value("HF_TOKEN") or _load_env_value("HUGGING_FACE_HUB_TOKEN")


def build_text_adapter(config: DHEConfig) -> TextEmbeddingAdapter:
    requested = config.text_adapter.backend.lower()
    if requested == "hashed":
        adapter = HashedTextVectorizer(config.encoder.input_dim)
        config.encoder.input_dim = adapter.output_dim
        return adapter
    if requested == "llama32":
        has_local_model = bool(config.text_adapter.local_model_path.strip())
        has_token = bool(_load_env_value("HF_TOKEN") or _load_env_value("HUGGING_FACE_HUB_TOKEN"))
        if not has_local_model and not has_token and config.text_adapter.allow_fallback:
            adapter = HashedTextVectorizer(config.encoder.input_dim)
            config.encoder.input_dim = adapter.output_dim
            return adapter
        try:
            adapter = Llama32TextEmbedder(
                model_id=config.text_adapter.model_id,
                local_model_path=config.text_adapter.local_model_path,
                max_length=config.text_adapter.max_length,
                device=config.text_adapter.device,
            )
            config.encoder.input_dim = adapter.output_dim
            return adapter
        except Exception:
            if not config.text_adapter.allow_fallback:
                raise
            fallback = config.text_adapter.fallback_backend.lower()
            if fallback != "hashed":
                raise RuntimeError(f"Unsupported fallback text adapter: {fallback}") from None
            adapter = HashedTextVectorizer(config.encoder.input_dim)
            config.encoder.input_dim = adapter.output_dim
            return adapter
    raise ValueError(f"Unsupported text adapter backend: {config.text_adapter.backend}")
