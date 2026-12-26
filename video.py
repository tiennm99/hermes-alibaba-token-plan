"""Video generation: HappyHorse 1.1, HappyWan and Wan 3.0."""

from __future__ import annotations

import logging
from typing import Any

from agent.video_gen_provider import (
    DEFAULT_ASPECT_RATIO,
    DEFAULT_RESOLUTION,
    VideoGenProvider,
    error_response,
    save_url_video,
    success_response,
)

from . import client
from .client import TokenPlanError

logger = logging.getLogger(__name__)

RESOLUTIONS = ["480p", "720p", "1080p"]
WAN_RATIOS = ["16:9", "9:16", "1:1", "4:3", "3:4", "21:9"]
MODELS: dict[str, dict[str, Any]] = {
    # One entry for three model ids: -t2v, -i2v and -r2v, picked by the inputs.
    "happyhorse-1.1": {
        "display": "HappyHorse 1.1",
        "strengths": "3-15 s with sound, up to 9 reference images",
        "ratios": [*WAN_RATIOS, "9:21", "4:5", "5:4"],
        "duration": (3, 15),
        "references": {"image": 9},
        "seed": True,
    },
    "happywan": {
        "display": "HappyWan",
        "strengths": "2-45 s with sound, first and last frame, many references",
        "ratios": WAN_RATIOS,
        "duration": (2, 45),
        "references": {"image": 50, "video": 10, "audio": 10},
        "end_image": True,
        "audio": True,
    },
    "wan3.0-video": {
        "display": "Wan 3.0 Video",
        "strengths": "2-30 s with sound, first and last frame, references",
        "ratios": WAN_RATIOS,
        "duration": (2, 30),
        "references": {"image": 10, "video": 5, "audio": 5},
        "end_image": True,
        "audio": True,
        "seed": True,
    },
}
DEFAULT_MODEL = "happyhorse-1.1"
DEFAULT_DURATION = 5


def _invalid(message: str) -> TokenPlanError:
    return TokenPlanError(message, "invalid_request")


def _media(
    model: str, image_url: str | None, end_image_url: str | None, references: dict[str, list[str]]
) -> list[dict[str, str]]:
    meta = MODELS[model]
    if any(references.values()) and (image_url or end_image_url):
        raise _invalid("Reference media cannot be combined with image_url or end_image_url.")
    if end_image_url and not meta.get("end_image"):
        raise _invalid(f"{model} does not take an end frame.")
    if end_image_url and not image_url:
        raise _invalid("end_image_url needs image_url.")

    media = []
    if image_url:
        media.append({"type": "first_frame", "url": image_url})
    if end_image_url:
        media.append({"type": "last_frame", "url": end_image_url})
    for kind, urls in references.items():
        limit = meta["references"].get(kind, 0)
        if len(urls) > limit:
            raise _invalid(f"{model} takes at most {limit} reference {kind} items, not {len(urls)}.")
        for url in urls:
            if kind != "image" and not url.startswith(("http://", "https://")):
                raise _invalid(f"A reference {kind} must be a public URL; local files are not supported.")
            media.append({"type": f"reference_{kind}", "url": url})
    return media


def build_body(
    prompt: str,
    model: str,
    *,
    image_url: str | None = None,
    end_image_url: str | None = None,
    references: dict[str, list[str]] | None = None,
    duration: int | None = None,
    aspect_ratio: str = DEFAULT_ASPECT_RATIO,
    resolution: str = DEFAULT_RESOLUTION,
    audio: bool | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    """The API request for these inputs. An unsupported choice is refused, since every job costs credits."""
    meta = MODELS[model]
    references = references or {}
    has_references = any(references.values())
    media = _media(model, image_url, end_image_url, references)

    if resolution.lower() not in RESOLUTIONS:
        raise _invalid(f"resolution must be one of {', '.join(RESOLUTIONS)}, not {resolution}.")
    if aspect_ratio not in meta["ratios"]:
        raise _invalid(f"aspect_ratio must be one of {', '.join(meta['ratios'])} for {model}, not {aspect_ratio}.")
    duration = DEFAULT_DURATION if duration is None else duration
    low, high = meta["duration"]
    if not low <= duration <= high:
        raise _invalid(f"duration must be {low} to {high} seconds for {model}, not {duration}.")
    if audio is False and not meta.get("audio"):
        raise _invalid(f"{model} always adds sound; happywan and wan3.0-video can make a silent video.")
    if seed is not None and not meta.get("seed"):
        raise _invalid(f"{model} does not take a seed.")

    parameters: dict[str, Any] = {"resolution": resolution.upper(), "duration": duration, "watermark": False}
    api_model = model
    if model == "happyhorse-1.1":
        api_model += "-i2v" if image_url else "-r2v" if has_references else "-t2v"
        if not image_url:
            parameters["ratio"] = aspect_ratio
        elif aspect_ratio != DEFAULT_ASPECT_RATIO:
            raise _invalid(f"{model} always follows the shape of image_url; leave aspect_ratio out.")
    else:
        # Hermes sends the default ratio when none was asked for; a first frame then sets the shape.
        follow_image = bool(image_url) and aspect_ratio == DEFAULT_ASPECT_RATIO
        parameters["ratio"] = "adaptive" if follow_image else aspect_ratio
        if audio is not None:
            parameters["audio"] = audio
        if model == "happywan" and has_references:
            parameters["reference_task_type"] = "reference"
    if seed is not None:
        parameters["seed"] = seed

    inputs: dict[str, Any] = {"prompt": prompt}
    if media:
        inputs["media"] = media
    return {"model": api_model, "input": inputs, "parameters": parameters}


class TokenPlanVideoProvider(VideoGenProvider):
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
            {
                "id": model,
                "display": meta["display"],
                "strengths": meta["strengths"],
                "price": "Plan credits",
                "modalities": ["text", "image"],
                "min_duration": meta["duration"][0],
                "max_duration": meta["duration"][1],
            }
            for model, meta in MODELS.items()
        ]

    def default_model(self) -> str:
        return DEFAULT_MODEL

    def get_setup_schema(self) -> dict[str, Any]:
        return client.setup_schema("HappyHorse 1.1, HappyWan and Wan 3.0")

    def capabilities(self) -> dict[str, Any]:
        meta = MODELS.get(client.configured_model("video_gen") or DEFAULT_MODEL, MODELS[DEFAULT_MODEL])
        references = meta["references"]
        notes = ["every video uses plan credits: keep it short and at a low resolution unless asked otherwise"]
        notes.append("with image_url the video follows the image's shape unless another ratio than 16:9 is given")
        if not meta.get("end_image"):
            notes[-1] = "with image_url the video always follows the image's shape: leave aspect_ratio out"
        if references.get("video"):
            notes.append("reference videos and audio must be public URLs, not local files")
        return {
            "modalities": ["text", "image"],
            "aspect_ratios": list(meta["ratios"]),
            "resolutions": list(RESOLUTIONS),
            "min_duration": meta["duration"][0],
            "max_duration": meta["duration"][1],
            "supports_audio": bool(meta.get("audio")),
            "audio_always_on": not meta.get("audio"),
            "supports_seed": bool(meta.get("seed")),
            "supports_end_image": bool(meta.get("end_image")),
            "supports_negative_prompt": False,
            "max_reference_images": references.get("image", 0),
            "max_reference_videos": references.get("video", 0),
            "max_reference_audios": references.get("audio", 0),
            "description_notes": notes,
        }

    def generate(
        self,
        prompt: str,
        *,
        model: str | None = None,
        image_url: str | None = None,
        reference_image_urls: list[str] | None = None,
        duration: int | None = None,
        aspect_ratio: str = DEFAULT_ASPECT_RATIO,
        resolution: str = DEFAULT_RESOLUTION,
        negative_prompt: str | None = None,
        audio: bool | None = None,
        seed: int | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        prompt = (prompt or "").strip()
        chosen = model or DEFAULT_MODEL
        try:
            if not prompt:
                raise _invalid("A prompt is required.")
            if negative_prompt:
                raise _invalid("These models take no negative_prompt; describe what to avoid in the prompt.")
            chosen = client.pick_model(MODELS, model, DEFAULT_MODEL)
            body = build_body(
                prompt,
                chosen,
                image_url=image_url,
                end_image_url=kwargs.get("end_image_url"),
                references={
                    "image": reference_image_urls or [],
                    "video": kwargs.get("reference_video_urls") or [],
                    "audio": kwargs.get("reference_audio_urls") or [],
                },
                duration=duration,
                aspect_ratio=aspect_ratio,
                resolution=resolution,
                audio=audio,
                seed=seed,
            )
            chosen = body["model"]
            task_id, output = client.run_task("/services/aigc/video-generation/video-synthesis", body)
            video = output.get("video_url")
            if not video:
                raise TokenPlanError(f"Token Plan job {task_id} returned no video.", "empty_response")
        except TokenPlanError as exc:
            return error_response(
                error=str(exc),
                error_type=exc.error_type,
                provider=self.name,
                model=chosen,
                prompt=prompt,
                aspect_ratio=aspect_ratio,
            )
        try:
            video = str(save_url_video(video, prefix=chosen.replace(".", "_")))
            logger.info("Token Plan job %s saved to %s", task_id, video)
        except Exception as exc:
            # The video is already paid for, and its URL works for 24 hours.
            logger.warning("Could not save the generated video, returning its URL: %s", type(exc).__name__)
        return success_response(
            video=video,
            model=chosen,
            prompt=prompt,
            modality="image" if body["input"].get("media") else "text",
            aspect_ratio=body["parameters"].get("ratio", ""),
            duration=body["parameters"]["duration"],
            provider=self.name,
            extra={"task_id": task_id, "resolution": resolution},
        )
