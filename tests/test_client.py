import httpx
import pytest
from plugin import client

DONE = {"output": {"task_id": "t1", "task_status": "SUCCEEDED", "video_url": "https://example.com/v.mp4"}}
SUBMITTED = {"output": {"task_id": "t1", "task_status": "PENDING"}}


def test_redirect_is_refused_so_the_key_stays_on_the_api_host(api):
    api.replies = [httpx.Response(307, headers={"location": "https://evil.example.com/"}), DONE]
    with pytest.raises(client.TokenPlanError, match="HTTP 307"):
        client.request("POST", "/x", body={})
    assert [r.url.host for r in api.requests] == ["token-plan.ap-southeast-1.maas.aliyuncs.com"]


def test_missing_key_sends_nothing(api, monkeypatch):
    monkeypatch.setattr(client, "get_secret_str", lambda name: "")
    with pytest.raises(client.TokenPlanError) as error:
        client.request("POST", "/x", body={})
    assert error.value.error_type == "auth_required"
    assert not api.requests
    assert not client.has_key()


def test_unscoped_secret_error_means_no_key(monkeypatch):
    def refuse(name):
        raise RuntimeError("no profile scope")

    monkeypatch.setattr(client, "get_secret_str", refuse)
    assert client.has_key() is False


@pytest.mark.parametrize(
    "reply",
    [
        httpx.Response(400, json={"code": "InvalidParameter", "message": "bad size"}),
        {"code": "InvalidParameter", "message": "bad size"},
    ],
)
def test_api_error_is_reported_without_the_key(api, reply):
    api.replies = [reply]
    with pytest.raises(client.TokenPlanError, match="InvalidParameter: bad size") as error:
        client.request("POST", "/x", body={})
    assert "sk-sp" not in str(error.value)


@pytest.mark.parametrize("reply", [httpx.Response(502, text="<html>"), httpx.ReadTimeout("slow")])
def test_submit_is_never_repeated(api, reply):
    api.replies = [reply, SUBMITTED]
    with pytest.raises(client.TokenPlanError):
        client.run_task("/submit", {})
    assert len(api.requests) == 1


def test_polling_survives_short_outages(api):
    running = {"output": {"task_status": "RUNNING"}}
    api.replies = [SUBMITTED, httpx.Response(503), httpx.ReadTimeout("slow"), httpx.Response(429), running, DONE]
    assert client.run_task("/submit", {}) == ("t1", DONE["output"])
    assert api.requests[0].headers["X-DashScope-Async"] == "enable"
    assert api.requests[-1].url.path == "/api/v1/tasks/t1"


@pytest.mark.parametrize("status", ["FAILED", "CANCELED", "UNKNOWN"])
def test_failed_job_stops_polling(api, status):
    api.replies = [SUBMITTED, {"output": {"task_status": status, "code": "Bad", "message": "why"}}]
    with pytest.raises(client.TokenPlanError, match=f"{status}: Bad: why"):
        client.run_task("/submit", {})


def test_rejected_key_while_polling_is_an_error(api):
    api.replies = [SUBMITTED, httpx.Response(401, json={"code": "InvalidApiKey"})]
    with pytest.raises(client.TokenPlanError, match="InvalidApiKey"):
        client.run_task("/submit", {})


def test_polling_gives_up_at_the_deadline(api, monkeypatch):
    clock = iter(range(0, 10_000, 500))
    monkeypatch.setattr(client.time, "monotonic", lambda: next(clock))
    api.replies = [SUBMITTED, {"output": {"task_status": "RUNNING"}}]
    with pytest.raises(client.TokenPlanError, match="t1 did not finish") as error:
        client.run_task("/submit", {})
    assert error.value.error_type == "timeout"
