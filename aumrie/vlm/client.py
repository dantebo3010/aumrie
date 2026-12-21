"""Provider-agnostic, OpenAI-compatible vision-language client.

The default and documented target is a *local* open model behind llama.cpp's
``llama-server``, Ollama or vLLM, all of which speak the OpenAI chat-completions
protocol. A hosted OpenAI-compatible endpoint works too, but only through
environment variables; no model or provider name is hardcoded here.

Environment:

``AUMRIE_VLM_BASE_URL``   e.g. ``http://127.0.0.1:8095/v1`` (required)
``AUMRIE_VLM_API_KEY``    bearer token, if the server wants one (optional)
``AUMRIE_VLM_MODEL``      model id to send; omitted if unset (llama.cpp ignores it)
``AUMRIE_VLM_STRUCTURED`` ``json_schema`` (default), ``json_object`` or ``none``
``AUMRIE_VLM_MAX_TOKENS`` default 2048
``AUMRIE_VLM_TIMEOUT``    seconds, default 900 (CPU inference is slow)
``AUMRIE_VLM_IMAGE_MAX_SIDE`` longest image side sent to the model, default 1024
``AUMRIE_VLM_EXTRA_BODY`` JSON merged into the request body, e.g.
                          ``{"chat_template_kwargs": {"enable_thinking": false}}``
"""

from __future__ import annotations

import base64
import io
import json
import os
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol, Union

import httpx

Structured = Literal["json_schema", "json_object", "none"]
ImageInput = Union[str, Path, bytes, "PILImage"]  # noqa: UP007 - forward ref to PIL


class PILImage(Protocol):  # minimal structural type so PIL stays an implementation detail
    size: tuple[int, int]

    def save(self, fp: Any, format: str | None = None, **params: Any) -> None: ...


class VLMError(RuntimeError):
    pass


@dataclass
class VLMConfig:
    base_url: str | None = None
    api_key: str | None = None
    model: str | None = None
    structured: Structured = "json_schema"
    max_tokens: int = 2048
    temperature: float = 0.0
    timeout: float = 900.0
    image_max_side: int = 1024
    extra_body: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> VLMConfig:
        e = os.environ if env is None else env
        extra = e.get("AUMRIE_VLM_EXTRA_BODY")
        structured = e.get("AUMRIE_VLM_STRUCTURED", "json_schema")
        if structured not in ("json_schema", "json_object", "none"):
            raise VLMError(
                f"AUMRIE_VLM_STRUCTURED must be json_schema|json_object|none, got {structured!r}"
            )
        return cls(
            base_url=e.get("AUMRIE_VLM_BASE_URL") or None,
            api_key=e.get("AUMRIE_VLM_API_KEY") or None,
            model=e.get("AUMRIE_VLM_MODEL") or None,
            structured=structured,  # type: ignore[arg-type]
            max_tokens=int(e.get("AUMRIE_VLM_MAX_TOKENS", 2048)),
            timeout=float(e.get("AUMRIE_VLM_TIMEOUT", 900)),
            image_max_side=int(e.get("AUMRIE_VLM_IMAGE_MAX_SIDE", 1024)),
            extra_body=json.loads(extra) if extra else {},
        )


@dataclass
class VLMReply:
    text: str
    model: str | None
    structured: Structured
    elapsed_s: float
    usage: dict[str, Any] | None = None
    raw: dict[str, Any] | None = None


class VLMClient(Protocol):
    """Anything that can answer a prompt about one or more images."""

    @property
    def model_name(self) -> str | None: ...

    def complete(
        self,
        prompt: str,
        images: Sequence[ImageInput],
        schema: dict | None = None,
        schema_name: str = "response",
        system: str | None = None,
    ) -> VLMReply: ...


# --------------------------------------------------------------------------- images


def image_to_data_url(image: ImageInput, max_side: int = 1024, quality: int = 90) -> str:
    """Encode an image as a JPEG data URL, downscaling so the longest side <= ``max_side``.

    ``http(s)://`` and ``data:`` strings are passed through untouched.
    """
    if isinstance(image, str) and image.startswith(("http://", "https://", "data:")):
        return image
    from PIL import Image  # core dependency, imported lazily to keep import time low

    if isinstance(image, (str, Path)):
        img = Image.open(image)
    elif isinstance(image, (bytes, bytearray)):
        img = Image.open(io.BytesIO(image))
    else:
        img = image  # assume PIL.Image
    img = img.convert("RGB")
    if max_side and max(img.size) > max_side:
        scale = max_side / max(img.size)
        img = img.resize((max(1, round(img.size[0] * scale)), max(1, round(img.size[1] * scale))))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


# --------------------------------------------------------------------------- client


def response_format(mode: Structured, schema: dict | None, name: str) -> dict | None:
    """OpenAI-style ``response_format`` understood by llama.cpp, vLLM and Ollama."""
    if schema is None or mode == "none":
        return None
    if mode == "json_object":
        # llama.cpp also accepts a schema alongside json_object
        return {"type": "json_object", "schema": schema}
    return {"type": "json_schema", "json_schema": {"name": name, "schema": schema, "strict": False}}


class OpenAICompatClient:
    def __init__(self, config: VLMConfig, transport: httpx.BaseTransport | None = None):
        if not config.base_url:
            raise VLMError("AUMRIE_VLM_BASE_URL is not set; see README 'Local VLM'")
        self.config = config
        headers = {"Content-Type": "application/json"}
        if config.api_key:
            headers["Authorization"] = f"Bearer {config.api_key}"
        self._http = httpx.Client(
            base_url=config.base_url.rstrip("/"),
            headers=headers,
            timeout=config.timeout,
            transport=transport,
        )

    @property
    def model_name(self) -> str | None:
        return self.config.model

    def _body(self, prompt, images, schema, schema_name, system, mode) -> dict:
        content: list[dict] = [{"type": "text", "text": prompt}]
        for img in images:
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": image_to_data_url(img, self.config.image_max_side)},
                }
            )
        messages: list[dict] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": content})
        body: dict[str, Any] = {
            "messages": messages,
            "max_tokens": self.config.max_tokens,
            "temperature": self.config.temperature,
        }
        if self.config.model:
            body["model"] = self.config.model
        rf = response_format(mode, schema, schema_name)
        if rf is not None:
            body["response_format"] = rf
        body.update(self.config.extra_body)
        return body

    def complete(self, prompt, images, schema=None, schema_name="response", system=None):
        modes: list[Structured] = [self.config.structured]
        if schema is not None and self.config.structured == "json_schema":
            modes += ["json_object", "none"]  # graceful fallback for servers without schema support
        last_error = None
        for mode in modes:
            body = self._body(prompt, images, schema, schema_name, system, mode)
            t0 = time.perf_counter()
            resp = self._http.post("/chat/completions", json=body)
            elapsed = time.perf_counter() - t0
            if resp.status_code == 400 and mode != "none" and "response_format" in resp.text:
                last_error = resp.text
                continue
            if resp.status_code >= 400:
                raise VLMError(f"VLM server returned {resp.status_code}: {resp.text[:500]}")
            data = resp.json()
            try:
                msg = data["choices"][0]["message"]
            except (KeyError, IndexError) as exc:
                raise VLMError(f"unexpected response shape: {str(data)[:300]}") from exc
            text = msg.get("content") or ""
            return VLMReply(
                text=text,
                model=data.get("model") or self.config.model,
                structured=mode,
                elapsed_s=round(elapsed, 3),
                usage=data.get("usage"),
                raw=data,
            )
        raise VLMError(f"server rejected every response_format: {last_error}")

    def close(self) -> None:
        self._http.close()


class FakeVLMClient:
    """Deterministic stand-in for tests, demos and the no-model quickstart.

    ``responses`` is either a list of strings returned in order (the last one
    repeats) or a callable ``(prompt, images, schema) -> str``.
    """

    def __init__(self, responses: Sequence[str] | Callable[..., str], model: str = "fake-vlm"):
        self._responses = responses
        self._i = 0
        self._model = model
        self.calls: list[dict[str, Any]] = []

    @property
    def model_name(self) -> str | None:
        return self._model

    def complete(self, prompt, images, schema=None, schema_name="response", system=None):
        self.calls.append(
            {
                "prompt": prompt,
                "n_images": len(images),
                "schema": schema,
                "schema_name": schema_name,
                "system": system,
            }
        )
        if callable(self._responses):
            text = self._responses(prompt, images, schema)
        else:
            text = self._responses[min(self._i, len(self._responses) - 1)]
            self._i += 1
        return VLMReply(
            text=text,
            model=self._model,
            structured="json_schema" if schema else "none",
            elapsed_s=0.0,
        )


def client_from_env(env: dict[str, str] | None = None) -> OpenAICompatClient:
    return OpenAICompatClient(VLMConfig.from_env(env))
