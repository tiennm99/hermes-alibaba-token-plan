"""HTTP access to the Token Plan's native DashScope API, shared by both providers."""

from __future__ import annotations

import logging
import time
from typing import Any

import httpx
from agent.secret_scope import get_secret_str

logger = logging.getLogger(__name__)

PROVIDER = "alibaba-token-plan"
KEY_ENV = "ALIBABA_TOKEN_PLAN_API_KEY"
CONSOLE_URL = "https://modelstudio.console.alibabacloud.com/"
API = "https://token-plan.ap-southeast-1.maas.aliyuncs.com/api/v1"

POLL_INTERVAL_S = 10.0
# Hermes abandons a tool call after 420 seconds by default, and then nobody sees the job id.
JOB_DEADLINE_S = 360.0
MAY_BE_BILLED = "The job may still run and use credits; do not submit it again without asking the user."
_FINAL_FAILURES = {"FAILED", "CANCELED", "UNKNOWN"}


class TokenPlanError(Exception):
    """A failure whose message is safe to show to the model and the user."""

    def __init__(self, message: str, error_type: str = "api_error"):
        super().__init__(message)
        self.error_type = error_type


def api_key() -> str:
    return get_secret_str(KEY_ENV).strip()


def has_key() -> bool:
    # Hermes calls this while painting menus, where it must never raise.
    try:
        return bool(api_key())
    except Exception:
        return False


def configured_model(section: str) -> str | None:
    """``<section>.model`` from the active profile's config.yaml."""
    from hermes_cli.config import load_config_readonly

    try:
        value = (load_config_readonly().get(section) or {}).get("model")
    except Exception:
        return None
    return value.strip() if isinstance(value, str) and value.strip() else None


def pick_model(models: dict[str, Any], requested: str | None, default: str) -> str:
    model = (requested or "").strip() or default
    if model not in models:
        raise TokenPlanError(
            f"Model '{model}' is not supported by the {PROVIDER} plugin. Use one of: {', '.join(models)}.",
            "invalid_model",
        )
    return model


def setup_schema(tag: str) -> dict[str, Any]:
    return {
        "name": "Alibaba Cloud Token Plan",
        "badge": "subscription",
        "tag": tag,
        "env_vars": [{"key": KEY_ENV, "prompt": "Token Plan API key (sk-sp-...)", "url": CONSOLE_URL}],
    }


def _detail(data: dict[str, Any]) -> str:
    return ": ".join(str(data[key]) for key in ("code", "message") if data.get(key)) or "no details given"


def request(
    method: str, path: str, *, body: dict[str, Any] | None = None, timeout: float = 60.0, is_async: bool = False
) -> dict[str, Any]:
    """Send one request, without retries: a repeated submit could be billed twice."""
    key = api_key()
    if not key:
        raise TokenPlanError(f"{KEY_ENV} is not set for this Hermes profile.", "auth_required")
    headers = {"Authorization": f"Bearer {key}"}
    if is_async:
        headers["X-DashScope-Async"] = "enable"
    try:
        # A redirect would carry the key to another address, so none is followed.
        with httpx.Client(timeout=timeout, follow_redirects=False) as http:
            response = http.request(method, API + path, headers=headers, json=body)
    except (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout) as exc:
        raise TokenPlanError(f"Could not connect to Token Plan: {type(exc).__name__}", "network_error") from exc
    except httpx.HTTPError as exc:
        raise _unknown_outcome(f"Token Plan request failed: {type(exc).__name__}") from exc

    try:
        data = response.json()
    except ValueError:
        data = None
    if not isinstance(data, dict):
        data = {}
    if response.is_success and data and not data.get("code"):
        return data
    message = f"Token Plan returned HTTP {response.status_code}: {_detail(data)}"
    if response.status_code == 408 or response.status_code >= 500 or (response.is_success and not data):
        raise _unknown_outcome(message)
    raise TokenPlanError(message, "auth_error" if response.status_code in (401, 403) else "api_error")


def _unknown_outcome(message: str) -> TokenPlanError:
    return TokenPlanError(f"{message}. {MAY_BE_BILLED}", "outcome_unknown")


def run_task(path: str, body: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """Submit an asynchronous job and wait for it. Returns ``(task_id, output)``."""
    deadline = time.monotonic() + JOB_DEADLINE_S
    submitted = request("POST", path, body=body, is_async=True, timeout=120.0)
    task_id = (submitted.get("output") or {}).get("task_id")
    if not task_id:
        raise _unknown_outcome("Token Plan returned no task_id")
    logger.info("Token Plan job %s submitted", task_id)

    while time.monotonic() < deadline:
        time.sleep(POLL_INTERVAL_S)
        try:
            output = request("GET", f"/tasks/{task_id}", timeout=20.0).get("output") or {}
        except TokenPlanError as exc:
            if exc.error_type in ("auth_error", "auth_required"):
                raise TokenPlanError(f"Lost track of job {task_id}: {exc} {MAY_BE_BILLED}", exc.error_type) from exc
            continue  # A bad answer says nothing about the job, which is already billed.
        status = output.get("task_status")
        if status == "SUCCEEDED":
            return task_id, output
        if status in _FINAL_FAILURES:
            raise TokenPlanError(f"Token Plan job {task_id} ended as {status}: {_detail(output)}", "job_failed")
    raise TokenPlanError(
        f"Token Plan job {task_id} did not finish within {int(JOB_DEADLINE_S)} seconds. {MAY_BE_BILLED}", "timeout"
    )
