"""模型请求、供应商适配和函数模板采样接口。"""

from __future__ import annotations

import importlib.metadata
import json
import os
import time
import urllib.error
import urllib.request
from urllib.parse import urlsplit
from urllib.parse import urlunsplit
from dataclasses import dataclass
from dataclasses import field
from typing import Any
from typing import Callable
from typing import Dict
from typing import List
from typing import Mapping
from typing import Optional
from typing import Protocol
from typing import Sequence
from typing import runtime_checkable


@dataclass(frozen=True)
class LLMRequest:
    messages: Sequence[Mapping[str, str]]
    model: str
    temperature: float = 0.2
    # None leaves the output-token limit unset in the request.
    # OpenAI-compatible services determine the maximum length based on their own context window.
    max_tokens: Optional[int] = None
    top_p: Optional[float] = None
    presence_penalty: Optional[float] = None
    frequency_penalty: Optional[float] = None
    timeout_s: float = 120.0
    call_id: Optional[int] = None


@dataclass
class LLMResponse:
    request: LLMRequest
    payload: Dict[str, Any]
    text: str
    runtime_s: float
    usage: Dict[str, int] = field(default_factory=dict)
    provider: str = "unknown"


@runtime_checkable
class LLMClient(Protocol):
    """Minimal synchronous call interface implemented by all model integrations."""

    provider: str

    def complete(self, request: LLMRequest) -> LLMResponse:
        ...


def _url(base_url: str, path: str) -> str:
    base = base_url.rstrip("/")
    if path == "/v1/messages" and base.endswith("/v1"):
        return base + "/messages"
    if base.endswith(path):
        return base
    return base + "/" + path.lstrip("/")


def redact_api_url(value: Optional[str]) -> Optional[str]:
    """Remove userinfo and query tokens that may be included in URLs for experiment metadata."""
    if value is None:
        return None
    try:
        parsed = urlsplit(str(value))
        if not parsed.scheme or not parsed.netloc:
            return str(value)
        hostname = parsed.hostname or ""
        if parsed.port is not None:
            hostname += ":%d" % parsed.port
        return urlunsplit((parsed.scheme, hostname, parsed.path, "", ""))
    except ValueError:
        return "<redacted-endpoint>"


def _post_json(url: str, payload: Mapping[str, Any], headers: Mapping[str, str], timeout_s: float) -> Dict[str, Any]:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers=dict(headers),
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=None if timeout_s is None else float(timeout_s)) as response:
            raw = response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError("LLM HTTP %s: %s" % (exc.code, detail[:1000])) from exc
    except urllib.error.URLError as exc:
        raise RuntimeError("Cannot connect to LLM API %s: %s" % (url, exc.reason)) from exc
    try:
        result = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RuntimeError("LLM return is not valid JSON: %s" % raw[:1000]) from exc
    if not isinstance(result, dict):
        raise RuntimeError("LLM response top-level is not an object")
    return result


def _normalize_usage(usage: Any, input_keys: Sequence[str], output_keys: Sequence[str]) -> Dict[str, int]:
    if not isinstance(usage, Mapping):
        return {}
    result = {str(key): int(value) for key, value in usage.items() if isinstance(value, (int, float))}
    input_count = next((result[key] for key in input_keys if key in result), None)
    output_count = next((result[key] for key in output_keys if key in result), None)
    if input_count is not None:
        result["input_tokens"] = input_count
    if output_count is not None:
        result["output_tokens"] = output_count
    if input_count is not None or output_count is not None:
        result["total_tokens"] = (input_count or 0) + (output_count or 0)
    return result


def _openai_text(payload: Mapping[str, Any]) -> str:
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        raise RuntimeError("LLM response missing choices")
    message = choices[0].get("message", {})
    content = message.get("content") if isinstance(message, Mapping) else None
    if isinstance(content, list):
        content = "".join(item.get("text", "") for item in content if isinstance(item, Mapping))
    if not isinstance(content, str) or not content.strip():
        content = message.get("reasoning_content") if isinstance(message, Mapping) else None
    if not isinstance(content, str) or not content.strip():
        raise RuntimeError("LLM response has no available text content")
    return content


class OpenAICompatibleClient:
    """OpenAI Chat Completions protocol; can connect to OpenAI, cloud-compatible APIs, and local services."""

    provider = "openai_compatible"

    def __init__(
        self,
        api_base_url: str,
        api_key: str = "dummy",
        *,
        extra_body: Optional[Mapping[str, Any]] = None,
        headers: Optional[Mapping[str, str]] = None,
    ):
        self.api_base_url = api_base_url.rstrip("/")
        self.api_key = api_key or "dummy"
        self.extra_body = dict(extra_body or {})
        self.headers = dict(headers or {})

    def complete(self, request: LLMRequest) -> LLMResponse:
        payload = {
            "model": request.model,
            "messages": list(request.messages),
            "temperature": float(request.temperature),
            **self.extra_body,
        }
        if request.max_tokens is not None:
            payload["max_tokens"] = int(request.max_tokens)
        if request.top_p is not None:
            payload["top_p"] = float(request.top_p)
        if request.presence_penalty is not None:
            payload["presence_penalty"] = float(request.presence_penalty)
        if request.frequency_penalty is not None:
            payload["frequency_penalty"] = float(request.frequency_penalty)
        headers = {
            "Content-Type": "application/json",
            "Authorization": "Bearer %s" % self.api_key,
            **self.headers,
        }
        started = time.perf_counter()
        result = _post_json(_url(self.api_base_url, "/chat/completions"), payload, headers, request.timeout_s)
        return LLMResponse(
            request=request,
            payload=result,
            text=_openai_text(result),
            runtime_s=time.perf_counter() - started,
            usage=_normalize_usage(result.get("usage"), ("prompt_tokens", "input_tokens"), ("completion_tokens", "output_tokens")),
            provider=self.provider,
        )


class AnthropicClient:
    """Anthropic native Messages API adapter."""

    provider = "anthropic"

    def __init__(self, api_key: str, api_base_url: str = "https://api.anthropic.com", *, headers: Optional[Mapping[str, str]] = None):
        if not api_key:
            raise ValueError("Anthropic requires an API key; can set ANTHROPIC_API_KEY")
        self.api_key = api_key
        self.api_base_url = api_base_url.rstrip("/")
        self.headers = dict(headers or {})

    def complete(self, request: LLMRequest) -> LLMResponse:
        system = "\n\n".join(str(item.get("content", "")) for item in request.messages if item.get("role") == "system")
        messages = [
            {"role": str(item.get("role", "user")), "content": str(item.get("content", ""))}
            for item in request.messages if item.get("role") != "system"
        ]
        payload: Dict[str, Any] = {
            "model": request.model,
            "messages": messages,
            "max_tokens": int(request.max_tokens) if request.max_tokens is not None else None,
            "temperature": float(request.temperature),
        }
        if system:
            payload["system"] = system
        headers = {
            "Content-Type": "application/json",
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
            **self.headers,
        }
        started = time.perf_counter()
        result = _post_json(_url(self.api_base_url, "/v1/messages"), payload, headers, request.timeout_s)
        content = result.get("content")
        text = "".join(
            str(block.get("text", "")) for block in content
            if isinstance(block, Mapping) and block.get("type") == "text"
        ) if isinstance(content, list) else ""
        if not text.strip():
            raise RuntimeError("Anthropic response has no available text content")
        return LLMResponse(
            request=request,
            payload=result,
            text=text,
            runtime_s=time.perf_counter() - started,
            usage=_normalize_usage(result.get("usage"), ("input_tokens",), ("output_tokens",)),
            provider=self.provider,
        )


class OllamaClient:
    """Ollama native /api/chat adapter, explicitly disabling its default streaming response."""

    provider = "ollama"

    def __init__(self, api_base_url: str = "http://127.0.0.1:11434", *, api_key: str = "", headers: Optional[Mapping[str, str]] = None):
        self.api_base_url = api_base_url.rstrip("/")
        self.api_key = api_key
        self.headers = dict(headers or {})

    def complete(self, request: LLMRequest) -> LLMResponse:
        payload = {
            "model": request.model,
            "messages": list(request.messages),
            "stream": False,
            "options": {
                "temperature": float(request.temperature),
                "num_predict": int(request.max_tokens) if request.max_tokens is not None else -1,
            },
        }
        headers = {"Content-Type": "application/json", **self.headers}
        if self.api_key:
            headers["Authorization"] = "Bearer %s" % self.api_key
        started = time.perf_counter()
        result = _post_json(_url(self.api_base_url, "/api/chat"), payload, headers, request.timeout_s)
        message = result.get("message", {})
        text = message.get("content") if isinstance(message, Mapping) else None
        if not isinstance(text, str) or not text.strip():
            raise RuntimeError("Ollama response has no available text content")
        usage = _normalize_usage(
            {"prompt_eval_count": result.get("prompt_eval_count"), "eval_count": result.get("eval_count")},
            ("prompt_eval_count",), ("eval_count",),
        )
        return LLMResponse(request, result, text, time.perf_counter() - started, usage, self.provider)


class TransformersClient:
    """Optional local Hugging Face Transformers integration; loads model only on first call."""

    provider = "transformers"

    def __init__(self, *, device_map: str = "auto", torch_dtype: str = "auto", cache_dir: Optional[str] = None, trust_remote_code: bool = False):
        self.device_map = device_map
        self.torch_dtype = torch_dtype
        self.cache_dir = cache_dir
        self.trust_remote_code = bool(trust_remote_code)
        self._loaded_model_name: Optional[str] = None
        self._tokenizer = None
        self._model = None
        self._torch = None

    def _load(self, model_name: str) -> None:
        if self._loaded_model_name == model_name:
            return
        try:
            import torch
            from transformers import AutoModelForCausalLM
            from transformers import AutoTokenizer
        except ImportError as exc:
            raise RuntimeError("本地 Transformers 接入需要安装 requirements.txt 中的依赖") from exc
        common = {"cache_dir": self.cache_dir, "trust_remote_code": self.trust_remote_code}
        common = {key: value for key, value in common.items() if value is not None}
        tokenizer = AutoTokenizer.from_pretrained(model_name, **common)
        dtype = self.torch_dtype
        if isinstance(dtype, str) and dtype != "auto":
            dtype = getattr(torch, dtype, None)
            if dtype is None:
                raise ValueError("Unsupported torch_dtype: %s" % self.torch_dtype)
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            device_map=self.device_map,
            torch_dtype=dtype,
            **common,
        )
        self._torch, self._tokenizer, self._model = torch, tokenizer, model
        self._loaded_model_name = model_name

    def complete(self, request: LLMRequest) -> LLMResponse:
        self._load(request.model)
        tokenizer = self._tokenizer
        torch = self._torch
        messages = [dict(item) for item in request.messages]
        if getattr(tokenizer, "chat_template", None):
            input_ids = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt")
        else:
            rendered = "\n".join("%s: %s" % (item.get("role", "user"), item.get("content", "")) for item in messages)
            input_ids = tokenizer(rendered, return_tensors="pt").input_ids
        input_ids = input_ids.to(self._model.device)
        generation_options: Dict[str, Any] = {"do_sample": request.temperature > 0}
        if request.max_tokens is not None:
            generation_options["max_new_tokens"] = int(request.max_tokens)
        if request.temperature > 0:
            generation_options["temperature"] = float(request.temperature)
        started = time.perf_counter()
        with torch.inference_mode():
            output_ids = self._model.generate(input_ids=input_ids, **generation_options)
        generated_ids = output_ids[0, input_ids.shape[-1]:]
        text = tokenizer.decode(generated_ids, skip_special_tokens=True)
        if not text.strip():
            raise RuntimeError("Local Transformers model did not generate available text")
        input_count = int(input_ids.shape[-1])
        output_count = int(generated_ids.shape[-1])
        payload = {"source": "transformers", "model": request.model, "input_tokens": input_count, "output_tokens": output_count}
        return LLMResponse(
            request, payload, text, time.perf_counter() - started,
            {"input_tokens": input_count, "output_tokens": output_count, "total_tokens": input_count + output_count},
            self.provider,
        )


class ResponseFileClient:
    """Replay offline model responses in order of 0001.txt, 0002.txt, facilitating workflow execution without API."""

    provider = "response_file"

    def __init__(self, response_dir: str):
        self.response_dir = os.path.abspath(response_dir)
        self.calls = 0

    def complete(self, request: LLMRequest) -> LLMResponse:
        if request.call_id is None:
            self.calls += 1
            index = self.calls
        else:
            index = request.call_id
        path = os.path.join(self.response_dir, "%04d.txt" % index)
        if not os.path.isfile(path):
            raise RuntimeError("Offline response file does not exist: %s" % path)
        started = time.perf_counter()
        with open(path, "r", encoding="utf-8") as handle:
            text = handle.read()
        payload = {"choices": [{"message": {"content": text}}], "source": "response_file", "path": path}
        return LLMResponse(request, payload, text, time.perf_counter() - started, {}, self.provider)


DEFAULT_API_BASE_URLS = {
    "openai": "https://api.openai.com/v1",
    "openai_compatible": "https://api.openai.com/v1",
    "anthropic": "https://api.anthropic.com",
    "ollama": "http://127.0.0.1:11434",
    "transformers": "",
    "response_file": "",
}

DEFAULT_API_KEY_ENVS = {
    "openai": "OPENAI_API_KEY",
    "openai_compatible": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "ollama": "OLLAMA_API_KEY",
    "transformers": "",
    "response_file": "",
}

def provider_defaults(provider: str) -> Dict[str, str]:
    """Return shared endpoint and authentication-variable defaults."""
    name = provider.strip().lower()
    return {"api_base_url": DEFAULT_API_BASE_URLS.get(name, ""),
            "api_key_env": DEFAULT_API_KEY_ENVS.get(name, "")}


ProviderFactory = Callable[..., LLMClient]
_PROVIDER_FACTORIES: Dict[str, ProviderFactory] = {}
_ENTRY_POINTS_LOADED = False


def register_llm_provider(name: str, factory: ProviderFactory, *, replace: bool = False) -> None:
    """Register custom adapters; third-party packages can also use ``eos.llm_providers`` entry point."""
    key = str(name).strip().lower()
    if not key:
        raise ValueError("provider name cannot be empty")
    if key in _PROVIDER_FACTORIES and not replace:
        raise ValueError("LLM provider already registered: %s" % key)
    _PROVIDER_FACTORIES[key] = factory


def _load_entry_points() -> None:
    global _ENTRY_POINTS_LOADED
    if _ENTRY_POINTS_LOADED:
        return
    _ENTRY_POINTS_LOADED = True
    try:
        points = importlib.metadata.entry_points()
        selected = points.select(group="eos.llm_providers") if hasattr(points, "select") else points.get("eos.llm_providers", ())
        for point in selected:
            if point.name.lower() not in _PROVIDER_FACTORIES:
                _PROVIDER_FACTORIES[point.name.lower()] = point.load()
    except Exception as exc:
        raise RuntimeError("Failed to load custom LLM provider entry: %s" % exc) from exc


def create_llm_client(provider: str = "openai_compatible", **config: Any) -> LLMClient:
    """Create built-in or extended LLM client from unified configuration."""
    _load_entry_points()
    name = str(provider or "openai_compatible").lower()
    factory = _PROVIDER_FACTORIES.get(name)
    if factory is None:
        raise ValueError("Unknown LLM provider %r; available items: %s" % (name, ", ".join(sorted(_PROVIDER_FACTORIES))))
    defaults = {key: value for key, value in provider_defaults(name).items() if value}
    return factory(**{**defaults, **{k: v for k, v in config.items() if v is not None}})


def available_llm_providers() -> List[str]:
    """Return names of registered built-in and extended providers."""
    _load_entry_points()
    return sorted(_PROVIDER_FACTORIES)


def _openai_factory(**config: Any) -> LLMClient:
    return OpenAICompatibleClient(
        config.get("api_base_url") or DEFAULT_API_BASE_URLS["openai"],
        config.get("api_key") or os.environ.get(config.get("api_key_env") or DEFAULT_API_KEY_ENVS["openai"], ""),
        extra_body=config.get("extra_body", config.get("provider_options", {}).get("extra_body")),
        headers=config.get("headers", config.get("provider_options", {}).get("headers")),
    )


def _anthropic_factory(**config: Any) -> LLMClient:
    key = config.get("api_key") or os.environ.get(config.get("api_key_env") or DEFAULT_API_KEY_ENVS["anthropic"], "")
    options = config.get("provider_options") or {}
    return AnthropicClient(key, config.get("api_base_url") or DEFAULT_API_BASE_URLS["anthropic"], headers=options.get("headers"))


def _ollama_factory(**config: Any) -> LLMClient:
    options = config.get("provider_options") or {}
    key = config.get("api_key") or os.environ.get(config.get("api_key_env") or DEFAULT_API_KEY_ENVS["ollama"], "")
    return OllamaClient(config.get("api_base_url") or DEFAULT_API_BASE_URLS["ollama"], api_key=key, headers=options.get("headers"))


def _transformers_factory(**config: Any) -> LLMClient:
    options = config.get("provider_options") or {}
    return TransformersClient(
        device_map=options.get("device_map", "auto"), torch_dtype=options.get("torch_dtype", "auto"),
        cache_dir=options.get("cache_dir"), trust_remote_code=options.get("trust_remote_code", False),
    )


def _response_file_factory(**config: Any) -> LLMClient:
    if not config.get("response_dir"):
        raise ValueError("response_file provider requires response_dir")
    return ResponseFileClient(str(config["response_dir"]))


register_llm_provider("openai_compatible", _openai_factory)
register_llm_provider("openai", _openai_factory)
register_llm_provider("anthropic", _anthropic_factory)
register_llm_provider("ollama", _ollama_factory)
register_llm_provider("transformers", _transformers_factory)
register_llm_provider("response_file", _response_file_factory)


__all__ = [
    "provider_defaults",
    "AnthropicClient",
    "LLMClient",
    "LLMRequest",
    "LLMResponse",
    "OllamaClient",
    "OpenAICompatibleClient",
    "ResponseFileClient",
    "TransformersClient",
    "available_llm_providers",
    "create_llm_client",
    "redact_api_url",
    "register_llm_provider",
]
