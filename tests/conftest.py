"""Loads the plugin the way Hermes does, over small stand-ins for the Hermes modules it imports."""

import importlib.util
import json
import sys
import types
from pathlib import Path

import httpx
import pytest

ROOT = Path(__file__).resolve().parent.parent


def _module(name, **attributes):
    module = types.ModuleType(name)
    module.__dict__.update(attributes)
    sys.modules[name] = module


class _Provider:
    pass


def _normalize(value):
    return [item.strip() for item in value if item.strip()] or None


def _error(**fields):
    return {"success": False, **fields}


def _success(**fields):
    return {"success": True, **(fields.pop("extra", None) or {}), **fields}


RATIOS = ("landscape", "square", "portrait")
_module("agent")
_module("agent.secret_scope", get_secret_str=lambda name, default="": default)
_module("agent.file_safety", get_read_block_error=lambda path: "blocked" if path.endswith("blocked.png") else None)
_module(
    "agent.image_gen_provider",
    DEFAULT_ASPECT_RATIO="landscape",
    ImageGenProvider=_Provider,
    error_response=_error,
    success_response=_success,
    normalize_reference_images=_normalize,
    resolve_aspect_ratio=lambda value: value if value in RATIOS else "landscape",
    save_url_image=lambda url, prefix: f"/cache/{prefix}.png",
)
_module(
    "agent.video_gen_provider",
    DEFAULT_ASPECT_RATIO="16:9",
    DEFAULT_RESOLUTION="720p",
    VideoGenProvider=_Provider,
    error_response=_error,
    success_response=_success,
    save_url_video=lambda url, prefix: f"/cache/{prefix}.mp4",
)
_module("hermes_cli")
_module("hermes_cli.config", load_config_readonly=lambda: {})

_spec = importlib.util.spec_from_file_location("plugin", ROOT / "__init__.py", submodule_search_locations=[str(ROOT)])
_plugin = importlib.util.module_from_spec(_spec)
sys.modules["plugin"] = _plugin
_spec.loader.exec_module(_plugin)


@pytest.fixture
def plugin():
    class Context:
        def register_image_gen_provider(self, provider):
            self.image = provider

        def register_video_gen_provider(self, provider):
            self.video = provider

    context = Context()
    _plugin.register(context)
    return context


@pytest.fixture
def api(monkeypatch):
    """Records the requests and answers them from ``api.replies``, in order."""
    from plugin import client

    class Api:
        requests = []
        replies = []

        def body(self, index=0):
            return json.loads(self.requests[index].content)

    recorder = Api()
    recorder.requests, recorder.replies = [], []

    def handle(request):
        recorder.requests.append(request)
        reply = recorder.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply if isinstance(reply, httpx.Response) else httpx.Response(200, json=reply)

    real_client = httpx.Client
    monkeypatch.setattr(client.httpx, "Client", lambda **kw: real_client(transport=httpx.MockTransport(handle), **kw))
    monkeypatch.setattr(client, "get_secret_str", lambda name: "sk-sp-test" if name == client.KEY_ENV else "")
    monkeypatch.setattr(client.time, "sleep", lambda seconds: None)
    return recorder
