import base64

import pytest

PNG = b"\x89PNG\r\n\x1a\n" + b"0" * 16
REPLY = {"output": {"choices": [{"message": {"content": [{"image": "https://example.com/a.png"}]}}]}}


def test_text_to_image_request(plugin, api):
    api.replies = [REPLY]
    result = plugin.image.generate("a cat", "square")
    assert api.requests[0].url.path == "/api/v1/services/aigc/multimodal-generation/generation"
    assert api.requests[0].headers["Authorization"] == "Bearer sk-sp-test"
    assert api.body() == {
        "model": "qwen-image-3.0-pro",
        "input": {"messages": [{"role": "user", "content": [{"text": "a cat"}]}]},
        "parameters": {"n": 1, "watermark": False, "size": "1024*1024"},
    }
    assert result["success"] and result["image"] == "/cache/qwen-image-3_0-pro.png" and result["modality"] == "text"


def test_edit_sends_images_in_order_and_keeps_the_shape(plugin, api, tmp_path):
    source = tmp_path / "a.png"
    source.write_bytes(PNG)
    api.replies = [REPLY]
    result = plugin.image.generate("edit", image_url=str(source), reference_image_urls=["https://example.com/b.png"])
    assert api.body()["input"]["messages"][0]["content"] == [
        {"image": "data:image/png;base64," + base64.b64encode(PNG).decode()},
        {"image": "https://example.com/b.png"},
        {"text": "edit"},
    ]
    assert "size" not in api.body()["parameters"]
    assert result["modality"] == "image" and result["aspect_ratio"] == ""


def test_edit_uses_a_ratio_that_was_asked_for(plugin, api):
    api.replies = [REPLY]
    plugin.image.generate("edit", "portrait", image_url="https://example.com/b.png")
    assert api.body()["parameters"]["size"] == "720*1280"


@pytest.mark.parametrize(
    "name, content",
    [
        ("secret.png", b"API_KEY=x"),
        ("creds.txt", b"BMW_TOKEN=secret-value-here"),
        ("blocked.png", PNG),
        ("empty.png", b""),
    ],
)
def test_unsafe_local_file_is_never_uploaded(plugin, api, tmp_path, name, content):
    path = tmp_path / name
    path.write_bytes(content)
    assert not plugin.image.generate("edit", image_url=str(path))["success"]
    assert not api.requests


def test_missing_and_oversized_files_are_refused(plugin, api, tmp_path):
    big = tmp_path / "big.png"
    big.write_bytes(PNG + b"0" * (10 * 1024 * 1024))
    assert "over 10 MB" in plugin.image.generate("edit", image_url=str(big))["error"]
    assert "Cannot read" in plugin.image.generate("edit", image_url=str(tmp_path / "none.png"))["error"]
    assert not api.requests


@pytest.mark.parametrize(
    "arguments",
    [
        {"prompt": "  "},
        {"prompt": "x", "model": "gpt-image-2"},
        {"prompt": "x", "reference_image_urls": ["https://example.com/a.png"] * 4},
    ],
)
def test_bad_arguments_cost_nothing(plugin, api, arguments):
    assert not plugin.image.generate(**arguments)["success"]
    assert not api.requests


def test_empty_answer_is_an_error(plugin, api):
    api.replies = [{"output": {"choices": []}}]
    assert plugin.image.generate("a cat")["error_type"] == "empty_response"


def test_url_is_returned_when_saving_fails(plugin, api, monkeypatch):
    from plugin import image

    def fail(url, prefix):
        raise OSError("disk full")

    monkeypatch.setattr(image, "save_url_image", fail)
    api.replies = [REPLY]
    assert plugin.image.generate("a cat")["image"] == "https://example.com/a.png"


def test_limits_follow_the_configured_model(plugin, monkeypatch):
    import hermes_cli.config as config

    assert plugin.image.capabilities()["max_source_images"] == 3
    monkeypatch.setattr(config, "load_config_readonly", lambda: {"image_gen": {"model": "wan2.7-image"}})
    assert plugin.image.capabilities()["max_source_images"] == 9


def test_real_bitmap_is_accepted(plugin, api, tmp_path):
    source = tmp_path / "a.bmp"
    source.write_bytes(b"BM" + (58).to_bytes(4, "little") + bytes(4) + (54).to_bytes(4, "little") + b"\x28" + bytes(43))
    api.replies = [REPLY]
    assert plugin.image.generate("edit", image_url=str(source))["success"]
    assert api.body()["input"]["messages"][0]["content"][0]["image"].startswith("data:image/bmp;base64,")
