import pytest
from plugin.client import TokenPlanError
from plugin.video import MODELS, build_body

IMAGE = "https://example.com/a.png"
CLIP = "https://example.com/a.mp4"


def test_text_to_video_end_to_end(plugin, api):
    api.replies = [
        {"output": {"task_id": "t1", "task_status": "PENDING"}},
        {"output": {"task_status": "SUCCEEDED", "video_url": CLIP}},
    ]
    result = plugin.video.generate("a cat", duration=3, resolution="480p")
    assert api.requests[0].url.path == "/api/v1/services/aigc/video-generation/video-synthesis"
    assert api.body() == {
        "model": "happyhorse-1.1-t2v",
        "input": {"prompt": "a cat"},
        "parameters": {"resolution": "480P", "duration": 3, "watermark": False, "ratio": "16:9"},
    }
    assert result["success"] and result["video"] == "/cache/happyhorse-1_1-t2v.mp4" and result["task_id"] == "t1"


def test_happyhorse_picks_its_model_from_the_inputs():
    first_frame = build_body("x", "happyhorse-1.1", image_url=IMAGE)
    assert first_frame["model"] == "happyhorse-1.1-i2v"
    assert first_frame["input"]["media"] == [{"type": "first_frame", "url": IMAGE}]
    assert "ratio" not in first_frame["parameters"]

    references = build_body("x", "happyhorse-1.1", references={"image": [IMAGE, IMAGE]}, aspect_ratio="4:5", seed=7)
    assert references["model"] == "happyhorse-1.1-r2v"
    assert references["input"]["media"] == [{"type": "reference_image", "url": IMAGE}] * 2
    assert references["parameters"]["ratio"] == "4:5" and references["parameters"]["seed"] == 7


@pytest.mark.parametrize("model", ["happywan", "wan3.0-video"])
def test_first_and_last_frame(model):
    body = build_body("x", model, image_url=IMAGE, end_image_url=IMAGE, audio=False)
    assert body["model"] == model
    assert [item["type"] for item in body["input"]["media"]] == ["first_frame", "last_frame"]
    assert body["parameters"]["ratio"] == "adaptive" and body["parameters"]["audio"] is False
    assert "reference_task_type" not in body["parameters"]


def test_reference_media_types():
    references = {"image": [IMAGE], "video": [CLIP], "audio": ["https://example.com/a.mp3"]}
    body = build_body("x", "happywan", references=references)
    assert [item["type"] for item in body["input"]["media"]] == [
        "reference_image",
        "reference_video",
        "reference_audio",
    ]
    assert body["parameters"]["reference_task_type"] == "reference"
    assert "reference_task_type" not in build_body("x", "wan3.0-video", references=references)["parameters"]


@pytest.mark.parametrize("model", MODELS)
def test_duration_limits(model):
    low, high = MODELS[model]["duration"]
    for duration in (low, high):
        assert build_body("x", model, duration=duration)["parameters"]["duration"] == duration
    for duration in (0, low - 1, high + 1):
        with pytest.raises(TokenPlanError, match="duration"):
            build_body("x", model, duration=duration)


@pytest.mark.parametrize(
    "model, arguments",
    [
        ("happyhorse-1.1", {"image_url": IMAGE, "end_image_url": IMAGE}),
        ("happyhorse-1.1", {"references": {"image": [IMAGE] * 10}}),
        ("happyhorse-1.1", {"references": {"video": [CLIP]}}),
        ("happyhorse-1.1", {"audio": False}),
        ("happyhorse-1.1", {"resolution": "540p"}),
        ("happyhorse-1.1", {"image_url": IMAGE, "aspect_ratio": "9:16"}),
        ("happywan", {"end_image_url": IMAGE}),
        ("happywan", {"image_url": IMAGE, "references": {"image": [IMAGE]}}),
        ("happywan", {"references": {"video": ["/tmp/a.mp4"]}}),
        ("happywan", {"seed": 1}),
        ("happywan", {"aspect_ratio": "4:5"}),
    ],
)
def test_unsupported_choices_are_refused(model, arguments):
    with pytest.raises(TokenPlanError):
        build_body("x", model, **arguments)


@pytest.mark.parametrize(
    "arguments", [{"prompt": ""}, {"prompt": "x", "model": "sora"}, {"prompt": "x", "negative_prompt": "y"}]
)
def test_bad_arguments_cost_nothing(plugin, api, arguments):
    assert not plugin.video.generate(**arguments)["success"]
    assert not api.requests


def test_failed_job_is_reported(plugin, api):
    api.replies = [{"output": {"task_id": "t1"}}, {"output": {"task_status": "FAILED", "message": "blocked"}}]
    result = plugin.video.generate("x")
    assert result["error_type"] == "job_failed" and "blocked" in result["error"]


def test_capabilities_follow_the_configured_model(plugin, monkeypatch):
    import hermes_cli.config as config

    assert plugin.video.capabilities()["max_reference_videos"] == 0
    assert plugin.video.capabilities()["audio_always_on"]
    monkeypatch.setattr(config, "load_config_readonly", lambda: {"video_gen": {"model": "happywan"}})
    capabilities = plugin.video.capabilities()
    assert capabilities["max_duration"] == 45 and capabilities["supports_end_image"]


FINISHED = [{"output": {"task_id": "t1"}}, {"output": {"task_status": "SUCCEEDED", "video_url": CLIP}}]


@pytest.mark.parametrize(
    "arguments, media",
    [
        ({"image_url": IMAGE}, [("first_frame", IMAGE)]),
        ({"image_url": IMAGE, "end_image_url": CLIP}, [("first_frame", IMAGE), ("last_frame", CLIP)]),
        ({"reference_image_urls": [IMAGE]}, [("reference_image", IMAGE)]),
        ({"reference_video_urls": [CLIP]}, [("reference_video", CLIP)]),
        ({"reference_audio_urls": [CLIP]}, [("reference_audio", CLIP)]),
    ],
)
def test_generate_sends_every_kind_of_input(plugin, api, arguments, media):
    api.replies = list(FINISHED)
    extras = {"upscale": None, "camera_motion": None}
    result = plugin.video.generate("x", model="wan3.0-video", audio=False, seed=7, **arguments, **extras)
    assert [(item["type"], item["url"]) for item in api.body()["input"]["media"]] == media
    assert api.body()["parameters"]["audio"] is False and api.body()["parameters"]["seed"] == 7
    assert result["success"] and result["modality"] == "image"


def test_url_is_returned_when_saving_fails(plugin, api, monkeypatch):
    from plugin import video

    def fail(url, prefix):
        raise ValueError("bad download")

    monkeypatch.setattr(video, "save_url_video", fail)
    api.replies = list(FINISHED)
    assert plugin.video.generate("x")["video"] == CLIP
