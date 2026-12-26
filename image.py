"""Image generation and editing: Qwen-Image 3.0 and Wan 2.7."""

from __future__ import annotations

import base64
import logging
import os
from typing import Any

from agent.file_safety import get_read_block_error
from agent.image_gen_provider import (
    DEFAULT_ASPECT_RATIO,
    ImageGenProvider,
    error_response,
    normalize_reference_images,
    resolve_aspect_ratio,
    save_url_image,
    success_response,
)

from . import client
from .client import TokenPlanError

logger = logging.getLogger(__name__)

MB = 1024 * 1024
MODELS: dict[str, dict[str, Any]] = {
    "qwen-image-3.0-pro": {
        "display": "Qwen-Image 3.0 Pro",
        "strengths": "Text-to-image, editing with up to 3 images",
        "max_images": 3,
        "max_bytes": 10 * MB,
    },
    "wan2.7-image-pro": {
        "display": "Wan 2.7 Image Pro",
        "strengths": "Text-to-image, editing with up to 9 images",
        "max_images": 9,
        "max_bytes": 20 * MB,
    },
    "wan2.7-image": {
        "display": "Wan 2.7 Image",
        "strengths": "Text-to-image, editing with up to 9 images",
        "max_images": 9,
        "max_bytes": 20 * MB,
    },
}
DEFAULT_MODEL = "qwen-image-3.0-pro"
SIZES = {"landscape": "1280*720", "square": "1024*1024", "portrait": "720*1280"}

_BMP_HEADERS = {size.to_bytes(4, "little") for size in (12, 40, 52, 56, 108, 124)}


def _mime(raw: bytes) -> str | None:
    if raw.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if raw.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        return "image/webp"
    # "BM" alone also starts ordinary text, so the reserved bytes and header size must fit too.
    if raw.startswith(b"BM") and raw[6:10] == bytes(4) and raw[14:18] in _BMP_HEADERS:
        return "image/bmp"
    return None


def _source(value: str, max_bytes: int) -> str:
    """A source image as the API takes it: a URL, or a data URI for a local file."""
    if value.startswith(("http://", "https://", "data:image/")):
        return value
    path = os.path.abspath(os.path.expanduser(value))
    if get_read_block_error(path):
        raise TokenPlanError("Hermes does not allow reading that source image.", "invalid_argument")
    try:
        with open(path, "rb") as file:
            raw = file.read(max_bytes + 1)
    except OSError as exc:
        raise TokenPlanError(f"Cannot read the source image: {exc.strerror}", "invalid_argument") from exc
    if len(raw) > max_bytes:
        raise TokenPlanError(f"The source image is over {max_bytes // MB} MB.", "invalid_argument")
    # The content decides, not the file name, so no other kind of file is ever uploaded.
    mime = _mime(raw)
    if mime is None:
        raise TokenPlanError("The source image must be a PNG, JPEG, WebP or BMP file.", "invalid_argument")
    return f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}"


def _first_image(data: dict[str, Any]) -> str:
    for choice in (data.get("output") or {}).get("choices") or []:
        for item in (choice.get("message") or {}).get("content") or []:
            if isinstance(item, dict) and item.get("image"):
                return item["image"]
    raise TokenPlanError("Token Plan returned no image.", "empty_response")


class TokenPlanImageProvider(ImageGenProvider):
    @property
    def name(self) -> str:
        return client.PROVIDER

    @property
    def display_name(self) -> str:
        return "Alibaba Cloud Token Plan"

    def is_available(self) -> bool:
        return client.has_key()

    def list_models(self) -> list[dict[str, Any]]:
        return [
            {"id": model, "display": meta["display"], "strengths": meta["strengths"], "price": "Plan credits"}
            for model, meta in MODELS.items()
        ]

    def default_model(self) -> str:
        return DEFAULT_MODEL

    def get_setup_schema(self) -> dict[str, Any]:
        return client.setup_schema("Qwen-Image 3.0 and Wan 2.7")

    def capabilities(self) -> dict[str, Any]:
        meta = MODELS.get(client.configured_model("image_gen") or DEFAULT_MODEL, MODELS[DEFAULT_MODEL])
        limit = meta["max_images"]
        return {"modalities": ["text", "image"], "max_reference_images": limit, "max_source_images": limit}

    def generate(
        self,
        prompt: str,
        aspect_ratio: str = DEFAULT_ASPECT_RATIO,
        *,
        image_url: str | None = None,
        reference_image_urls: list[str] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        prompt = (prompt or "").strip()
        aspect = resolve_aspect_ratio(aspect_ratio)
        model = kwargs.get("model") or DEFAULT_MODEL
        try:
            if not prompt:
                raise TokenPlanError("A prompt is required.", "invalid_argument")
            model = client.pick_model(MODELS, kwargs.get("model"), DEFAULT_MODEL)
            meta = MODELS[model]
            sources = normalize_reference_images([image_url or "", *(reference_image_urls or [])]) or []
            if len(sources) > meta["max_images"]:
                raise TokenPlanError(
                    f"{model} takes at most {meta['max_images']} source images, not {len(sources)}.",
                    "invalid_argument",
                )
            content = [{"image": _source(source, meta["max_bytes"])} for source in sources]
            parameters: dict[str, Any] = {"n": 1, "watermark": False}
            # Hermes sends the default ratio when none was asked for. On an edit that would
            # reshape the picture, so the model picks the size there.
            if not sources or aspect != DEFAULT_ASPECT_RATIO:
                parameters["size"] = SIZES[aspect]
            data = client.request(
                "POST",
                "/services/aigc/multimodal-generation/generation",
                body={
                    "model": model,
                    "input": {"messages": [{"role": "user", "content": [*content, {"text": prompt}]}]},
                    "parameters": parameters,
                },
                timeout=300.0,
            )
            image = _first_image(data)
        except TokenPlanError as exc:
            return error_response(
                error=str(exc),
                error_type=exc.error_type,
                provider=self.name,
                model=model,
                prompt=prompt,
                aspect_ratio=aspect,
            )
        try:
            image = str(save_url_image(image, prefix=model.replace(".", "_")))
        except Exception as exc:
            # The image is already paid for, and its URL works for 24 hours.
            logger.warning("Could not save the generated image, returning its URL: %s", type(exc).__name__)
        return success_response(
            image=image,
            model=model,
            prompt=prompt,
            aspect_ratio=aspect if "size" in parameters else "",
            provider=self.name,
            modality="image" if sources else "text",
        )
